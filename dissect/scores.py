"""Alignment scores of units and concepts, with their permutation null, computed exactly on the GPU.

All scores except AUPRC depend on the image-mask pairing only through a pixel sum
``X[t, s, c] = sum_x v(t, x) M_c(s, x)`` of a per-pixel value ``v`` of the unit in image t and the mask of
concept c in image s. One matrix product gives X for every pair (t, s), so every permutation of patients is a
sum over entries of X and needs no further pass over the pixels.

=============  ==========================================
score          v(t, x)
=============  ==========================================
IoU            [A_k(x_t) > T_k]
boundary IoU   inner border of that mask, against concept borders
AUC            mid-rank of the activation among all pixels
Pearson        standardised activation
=============  ==========================================
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------- scores from counts


def iou(inter, act, conc):
    union = act + conc - inter
    return torch.where(union > 0, inter / union.clamp(min=1), torch.zeros_like(inter))


def chance_corrected(observed, expected):
    """(score - E[score]) / (1 - E[score]), as in Cohen's kappa."""
    return (observed - expected) / (1 - expected).clamp(min=1e-6)


def auc_from_hist(pos, neg):
    """Pixel AUC from per-bin counts of concept (pos) and other (neg) pixels, bins low to high; ties count half."""
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def ap_from_hist(pos, neg):
    """Average precision, sweeping the threshold from the highest bin down."""
    tp, fp = np.cumsum(pos[::-1]), np.cumsum(neg[::-1])
    precision = np.divide(tp, tp + fp, out=np.zeros(len(tp)), where=tp + fp > 0)
    return float(np.sum(np.diff(np.r_[0, tp / pos.sum()]) * precision))


def ap_from_hists(pos, total):
    """``ap_from_hist`` for tensors ``... x bins`` of concept and of all pixels."""
    tp, n = pos.flip(-1).cumsum(-1), total.flip(-1).cumsum(-1)
    return (pos.flip(-1) * torch.where(n > 0, tp / n.clamp(min=1), torch.zeros_like(tp))).sum(-1) / pos.sum(-1).clamp(min=1)


def inner_border(mask, band):
    """Pixels of float ``... x H x W`` masks within ``band`` pixels of the outside (Cheng et al. 2021)."""
    shape = mask.shape
    x = F.pad(mask.reshape(-1, 1, *shape[-2:]), (1, 1, 1, 1))
    eroded = x
    for _ in range(band):  # iterated cross-shaped erosion, identical to scipy's binary_erosion
        eroded = -torch.maximum(F.max_pool2d(-eroded, (3, 1), 1, (1, 0)), F.max_pool2d(-eroded, (1, 3), 1, (0, 1)))
        eroded[..., 0, :] = eroded[..., -1, :] = 0
        eroded[..., :, 0] = eroded[..., :, -1] = 0
    return (x - eroded)[..., 1:-1, 1:-1].reshape(shape)


# ---------------------------------------------------------------- cohorts on the GPU


def permutation_matrix(strata, n_perm, seed, device):
    """``P x N^2`` one-hot rows: entry (p, t*N + s) is 1 when permutation p pairs image t with mask s."""
    rng = np.random.default_rng(seed)
    strata = np.asarray(strata)
    n = len(strata)
    perms = np.tile(np.arange(n), (n_perm, 1))
    for stratum in np.unique(strata):
        index = np.nonzero(strata == stratum)[0]
        perms[:, index] = index[rng.permuted(np.tile(np.arange(len(index)), (n_perm, 1)), axis=1)]
    matrix = torch.zeros(n_perm, n * n, device=device)
    columns = torch.as_tensor(np.arange(n) * n + perms, device=device)
    return matrix.scatter_(1, columns, 1.0)


class Masks:
    """Concept masks of one cohort prepared for counting. Padding belongs to no concept and to no activation mask."""

    def __init__(self, masks, valid, device, band=2, borders=False):
        masks = torch.as_tensor(masks, device=device)
        self.n, self.c, self.h, self.w = masks.shape
        self.device = device
        self.valid = torch.as_tensor(valid, device=device).reshape(self.n, -1)
        self.n_valid = float(self.valid.sum())
        flat = masks.reshape(self.n, self.c, -1) & self.valid[:, None]
        self.flat = flat.float()  # N x C x P
        self.area = self.flat.sum((0, 2))  # C
        self.border = inner_border(masks.float(), band).reshape(self.n, self.c, -1) * self.valid[:, None] if borders else None
        # Pixels fall into few distinct concept combinations ("patterns"), so any set statistic is a sum over patterns.
        code = torch.zeros(self.n, self.h * self.w, dtype=torch.int64, device=device)
        for c in range(self.c):
            code |= flat[:, c].long() << c
        code[~self.valid] = -1
        self.patterns, index = torch.unique(code, return_inverse=True)
        self.pattern_index = index  # N x P
        self.members = ((self.patterns[:, None] >> torch.arange(self.c, device=device)) & 1).bool()  # U x C
        self.members[self.patterns < 0] = False
        self.pattern_area = torch.bincount(index.reshape(-1), minlength=len(self.patterns)).float() * (self.patterns >= 0)

    def mean_mask(self):
        return self.flat.mean(0)  # C x P

    def upsample(self, maps):
        """``K x N x P`` activations at mask resolution from ``N x K x h x w`` maps; padding becomes -inf."""
        up = F.interpolate(maps, size=(self.h, self.w), mode="bilinear", align_corners=False) if maps.shape[-2:] != (self.h, self.w) else maps
        up = up.transpose(0, 1).reshape(maps.shape[1], self.n, -1)
        return up if bool(self.valid.all()) else up.masked_fill(~self.valid[None], float("-inf"))

    def cross(self, values, masks=None):
        """``X[k, t, s, c]`` for per-pixel ``values`` K x N x P."""
        masks = self.flat if masks is None else masks
        k, n = values.shape[:2]
        return (values.reshape(k * n, -1) @ masks.reshape(self.n * masks.shape[1], -1).T).reshape(k, n, self.n, -1)

    def pattern_counts(self, values, thresholds, strict=True):
        """Pixels per (unit, threshold, pattern) that are above each of the sorted ``thresholds`` (K x T)."""
        k, t, u = values.shape[0], thresholds.shape[1], len(self.patterns)
        bucket = torch.searchsorted(thresholds.contiguous(), values.reshape(k, -1).contiguous(), right=not strict)  # thresholds passed
        index = bucket * u + self.pattern_index.reshape(1, -1) + torch.arange(k, device=self.device)[:, None] * (t + 1) * u
        counts = torch.bincount(index.reshape(-1), minlength=k * (t + 1) * u).reshape(k, t + 1, u).float()
        counts[..., self.patterns < 0] = 0
        return counts.flip(1).cumsum(1).flip(1)[:, 1:]


def observed_iou(masks, values, thresholds, strict=True):
    """IoU of every concept (K x T x C) and active pixels (K x T) at each threshold (K x T, any order)."""
    ordered, order = thresholds.sort(1)
    counts = masks.pattern_counts(values, ordered, strict)
    counts = counts.gather(1, order.argsort(1)[..., None].expand_as(counts))
    act = counts.sum(-1)
    return iou(counts @ masks.members.float(), act[..., None], masks.area), act


# ---------------------------------------------------------------- permutation null


@dataclass
class NullTest:
    """Observed score, null mean and SD, one-sided p-value and chance-corrected score (K x C each)."""

    observed: torch.Tensor
    mean: torch.Tensor
    sd: torch.Tensor
    p: torch.Tensor

    @property
    def corrected(self):
        return chance_corrected(self.observed, self.mean)

    def numpy(self):
        return {"score": self.observed.cpu().numpy(), "null_mean": self.mean.cpu().numpy(), "null_sd": self.sd.cpu().numpy(), "p": self.p.cpu().numpy(), "corrected": self.corrected.cpu().numpy()}


def null_test(cross, permutations, score):
    """Compare ``score`` (a function of the paired sum K x C) with its values under permuted image-mask pairs."""
    k, n, _, c = cross.shape
    observed = score(torch.einsum("kttc->kc", cross))
    null = score((permutations @ cross.permute(1, 2, 0, 3).reshape(n * n, k * c)).reshape(-1, k, c))
    # A tolerance keeps rounding from deciding ties (a map that is the same in every image equals its own null).
    extreme = (null >= observed - 1e-6).sum(0)
    return NullTest(observed, null.mean(0), null.std(0), (1 + extreme) / (1 + null.shape[0]))


def iou_test(masks, active, permutations, borders=False):
    """Null test of the IoU of boolean ``active`` (K x N x P)."""
    active = active.float()
    concept = masks.flat
    if borders:
        active = inner_border(active.reshape(*active.shape[:2], masks.h, masks.w), 2).reshape(active.shape)
        concept = masks.border
    act, conc = active.sum((1, 2))[:, None], concept.sum((0, 2))
    return null_test(masks.cross(active, concept), permutations, lambda inter: iou(inter, act, conc))


def area_iou_test(masks, values, thresholds, permutations, strict=True):
    """Null test of the IoU when every concept has its own threshold (K x C)."""
    k, n = values.shape[:2]
    cross, act = [], []
    for c in range(masks.c):
        limit = thresholds[:, c, None, None]
        active = (values > limit if strict else values >= limit).float()
        cross.append((active.reshape(k * n, -1) @ masks.flat[:, c].T).reshape(k, n, n))
        act.append(active.sum((1, 2)))
    act = torch.stack(act, 1)
    return null_test(torch.stack(cross, -1), permutations, lambda inter: iou(inter, act, masks.area))


def rank_statistics(masks, values, n_bins):
    """Bin every pixel at the unit's activation quantiles: mid-ranks (K x N x P, scaled to [0, 1]) and AUPRC (K x C)."""
    k = values.shape[0]
    flat = values.reshape(k, -1)
    step = max(1, flat.shape[1] // 200_000)
    sample = flat[:, ::step].sort(1).values
    sample = sample[:, torch.linspace(0, sample.shape[1] - 1, n_bins - 1, device=flat.device).long()]
    bins = torch.searchsorted(sample.contiguous(), flat.contiguous())
    u = len(masks.patterns)
    index = bins * u + masks.pattern_index.reshape(1, -1) + torch.arange(k, device=flat.device)[:, None] * n_bins * u
    counts = torch.bincount(index.reshape(-1), minlength=k * n_bins * u).reshape(k, n_bins, u).float()
    counts[..., masks.patterns < 0] = 0
    total = counts.sum(-1)  # K x bins
    rank = (total.cumsum(1) - 0.5 * total) / masks.n_valid
    values_rank = (rank.gather(1, bins).reshape(values.shape)) * masks.valid
    ap = ap_from_hists((counts @ masks.members.float()).transpose(1, 2), total[:, None])
    return values_rank, ap


def auc_test(masks, ranks, permutations):
    pos, n = masks.area, masks.n_valid
    return null_test(masks.cross(ranks), permutations, lambda total: torch.where(pos > 0, (total * n - pos**2 / 2) / (pos * (n - pos)).clamp(min=1), torch.full_like(total, 0.5)))


def pearson_test(masks, values, permutations):
    values = torch.where(masks.valid[None], values, torch.zeros_like(values))
    mean = values.sum((1, 2), keepdim=True) / masks.n_valid
    centred = (values - mean) * masks.valid
    z = centred / (centred.square().sum((1, 2), keepdim=True) / masks.n_valid).sqrt().clamp(min=1e-12)
    share = masks.area / masks.n_valid
    sd = (share * (1 - share)).sqrt().clamp(min=1e-12)
    return null_test(masks.cross(z), permutations, lambda total: total / (masks.n_valid * sd))
