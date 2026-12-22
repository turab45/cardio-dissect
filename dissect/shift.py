"""Image-shift test: does a unit follow the heart, or does it stay at a fixed place?

The permutation test asks whether patient-to-patient differences in anatomy explain a unit's map. It cannot tell
a unit that ignores the heart from a unit that sees the heart when the heart is always in the same place (the images
are cropped around the LV). Here the images themselves are translated, as in the training augmentation (zero fill),
and the unit's map is compared with the concept at its new place and at its old place.
"""

import warnings

import numpy as np
import torch

from .native import pack, popcounts


def translate(tensor, dy, dx):
    """Shift the last two axes by (dy, dx) pixels with zero fill."""
    out = torch.zeros_like(tensor)
    h, w = tensor.shape[-2:]
    out[..., max(dy, 0) : h + min(dy, 0), max(dx, 0) : w + min(dx, 0)] = tensor[..., max(-dy, 0) : h + min(-dy, 0), max(-dx, 0) : w + min(-dx, 0)]
    return out


def directions(px):
    return ((px, 0), (-px, 0), (0, px), (0, -px))


def shift_test(ctx, extract, thresholds, concepts, n_boot=1000):
    """Follow index of every unit for its concept, pooled over four directions.

    ``extract(images)`` returns the layer's maps; ``thresholds`` (K) and ``concepts`` (K) give each unit's mask and label.
    Pixels in both the old and the new concept mask are ignored. ``follow`` is
    (hits_new - hits_old) / (hits_new + hits_old) with hits the share of each exclusive region that is active:
    +1 follows the anatomy, 0 no preference, -1 stays in place. Units with no activation in either region give NaN.
    """
    cfg, masks = ctx.cfg, ctx.report
    k, n = len(concepts), masks.n
    concepts = np.asarray(concepts)
    new_hits, old_hits, new_area, old_area = (np.zeros((k, n)) for _ in range(4))
    overlap, union = np.zeros(k), np.zeros(k)
    old = masks.bits.transpose(1, 0, 2)  # C x N x words
    for dy, dx in directions(cfg.shift_px):
        maps = extract(translate(ctx.report_cohort.images, dy, dx))
        moved = translate(torch.from_numpy(masks.masks), dy, dx).numpy()
        new = pack(moved, np.full(n, 0.5)).transpose(1, 0, 2)
        only_new, only_old = new & ~old, old & ~new
        size_new, size_old, size = popcounts(only_new), popcounts(only_old), popcounts(new)
        new_area += size_new[concepts]
        old_area += size_old[concepts]
        for units in np.array_split(np.arange(k), max(1, -(-k // cfg.unit_chunk))):
            active, label = pack(masks.upsample(maps[:, units]).numpy(), np.asarray(thresholds)[units], cfg.strict_threshold), concepts[units]
            new_hits[units] += popcounts(active & only_new[label])
            old_hits[units] += popcounts(active & only_old[label])
            inter = popcounts(active & new[label]).sum(1)
            overlap[units] += inter
            union[units] += popcounts(active).sum(1) + size[label].sum(1) - inter
    weights = np.random.default_rng(cfg.bootstrap_seed).multinomial(n, np.full(n, 1 / n), n_boot)
    weights = np.concatenate([np.ones((1, n)), weights]).T
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # silent units: all-NaN intervals
        rate_new, rate_old = new_hits @ weights / (new_area @ weights), old_hits @ weights / (old_area @ weights)
        follow = (rate_new - rate_old) / (rate_new + rate_old)
        low, high = np.nanquantile(follow[:, 1:], [0.025, 0.975], axis=1)
    follow = follow[:, 0]
    verdict = np.where(np.isnan(follow), "silent", np.where(low > 0, "follows", np.where(high < 0, "stays", "undecided")))
    return {"follow": follow, "follow_lo": low, "follow_hi": high, "shift_verdict": verdict, "shifted_iou": overlap / np.maximum(union, 1)}
