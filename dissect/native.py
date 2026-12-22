"""Bit-packed CPU scoring (kernels.c, compiled on first use). ``scores.py`` holds the dense reference it must match."""

import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .scores import rank_statistics

SOURCE = Path(__file__).with_name("kernels.c")


def _library():
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:12]
    target = Path(tempfile.gettempdir()) / f"cardiodissect_{os.getuid()}_{digest}.so"
    if not target.exists():
        partial = target.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-o", str(partial), str(SOURCE), "-lm"], check=True)
        partial.replace(target)
    return ctypes.CDLL(str(target))


_LIB = None


def _call(name, *args):
    global _LIB
    _LIB = _LIB or _library()
    converted = [a.ctypes.data_as(ctypes.c_void_p) if isinstance(a, np.ndarray) else ctypes.c_int(a) if isinstance(a, bool) else ctypes.c_int64(a) for a in args]
    getattr(_LIB, name)(*converted)


def pack(values, limits, strict=True):
    """Bits of ``values > limits`` (or >=): J x N x H x W float32 and J limits to J x N x words."""
    values = np.ascontiguousarray(values, dtype=np.float32)
    j, n, h, w = values.shape
    out = np.empty((j, n, h * ((w + 63) // 64)), dtype=np.uint64)
    _call("pack", values, np.ascontiguousarray(limits, dtype=np.float32), j, n, h, w, bool(strict), out)
    return out


def popcounts(bits):
    out = np.empty(bits.shape[:-1], dtype=np.int64)
    _call("popcounts", np.ascontiguousarray(bits), out.size, bits.shape[-1], out)
    return out


def border(bits, h, w, band):
    out = np.empty_like(bits)
    _call("border", np.ascontiguousarray(bits), int(np.prod(bits.shape[:-1])), h, (w + 63) // 64, w, band, out)
    return out


def permutation_indices(strata, n_perm, seed):
    """``P x N`` permutations of patients within strata: image t is paired with mask ``perms[p, t]``."""
    rng = np.random.default_rng(seed)
    strata = np.asarray(strata)
    perms = np.tile(np.arange(len(strata), dtype=np.int32), (n_perm, 1))
    for stratum in np.unique(strata):
        index = np.nonzero(strata == stratum)[0].astype(np.int32)
        perms[:, index] = index[rng.permuted(np.tile(np.arange(len(index)), (n_perm, 1)), axis=1)]
    return perms


def _result(raw, n_perm, to_score=lambda x: x, scale=1.0):
    score, mean = to_score(raw[..., 0]), to_score(raw[..., 1])
    return {"score": score, "null_mean": mean, "null_sd": raw[..., 2] * scale, "p": (1 + raw[..., 3]) / (1 + n_perm), "corrected": (score - mean) / np.maximum(1 - mean, 1e-6)}


class PackedMasks:
    """Concept masks of one cohort (N x C x H x W, bool) as bits, with the statistics every test needs."""

    def __init__(self, masks, valid, band=2):
        masks = np.asarray(masks) & np.asarray(valid)[:, None]
        self.n, self.c, self.h, self.w = masks.shape
        self.valid, self.all_valid, self.n_valid = np.asarray(valid), bool(np.all(valid)), float(np.sum(valid))
        self.masks = masks
        self.bits = pack(masks, np.full(self.n, 0.5))
        self.border_bits = border(self.bits, self.h, self.w, band)
        self.areas = popcounts(self.bits)  # N x C
        self.area, self.border_area = self.areas.sum(0).astype(float), popcounts(self.border_bits).sum(0).astype(float)
        self.band = band
        self._flat, self._adjoint = None, {}

    @property
    def flat(self):
        if self._flat is None:
            self._flat = torch.from_numpy(self.masks.reshape(self.n, self.c, -1)).float()
        return self._flat

    def upsample(self, maps):
        """K x N x H x W activations at mask resolution from N x K x h x w maps; padding becomes -inf."""
        up = F.interpolate(maps, size=(self.h, self.w), mode="bilinear", align_corners=False) if maps.shape[-2:] != (self.h, self.w) else maps
        up = up.transpose(0, 1).contiguous()
        return up if self.all_valid else up.masked_fill(~torch.from_numpy(self.valid)[None], float("-inf"))

    def cross(self, bits, paired=False, borders=False):
        """Cross-patient intersections J x N x N x C (image t, mask s)."""
        out = np.empty((bits.shape[0], self.n, self.n, self.c), dtype=np.int32)
        _call("cross_counts", np.ascontiguousarray(bits), self.border_bits if borders else self.bits, bits.shape[0], self.n, self.n, self.c, bits.shape[-1], bool(paired), out)
        return out

    def null_iou(self, cross, act, perms, borders=False):
        """Permutation test of the IoU; ``act`` is J or J x C active pixels."""
        act = act[:, None] if act.ndim == 1 else act
        size = np.ascontiguousarray(np.broadcast_to(act + (self.border_area if borders else self.area), (len(cross), self.c)), dtype=np.float64)
        raw = np.empty((len(cross), self.c, 4))
        _call("null_counts", cross, perms, size, len(cross), self.n, self.c, len(perms), True, raw)
        return _result(raw, len(perms))

    def iou_test(self, bits, perms, borders=False):
        if borders:
            bits = border(bits, self.h, self.w, self.band)
        return self.null_iou(self.cross(bits, borders=borders), popcounts(bits).sum(1), perms, borders)

    def area_test(self, bits, perms):
        """``bits`` is J x C x N x words: one activation mask per concept."""
        return self.null_iou(self.cross(bits, paired=True), popcounts(bits).sum(2), perms)

    def matched(self, bits, paired=False):
        """Observed IoU and the IoU expected for random patient pairs, without permutations (J x C each)."""
        cross = self.cross(bits, paired)
        inter = np.einsum("jttc->jc", cross).astype(float)
        expected = cross.sum((1, 2), dtype=np.int64) / self.n
        size = (popcounts(bits).sum(2) if paired else popcounts(bits).sum(1)[:, None]) + self.area
        return inter / np.maximum(size - inter, 1), expected / np.maximum(size - expected, 1)

    def null_sum(self, cross, perms):
        raw = np.empty((len(cross), self.c, 4))
        _call("null_sums", np.ascontiguousarray(cross, dtype=np.float32), perms, np.zeros((len(cross), self.c)), len(cross), self.n, self.c, len(perms), False, raw)
        return raw

    def adjoint(self, grid):
        """Masks pulled back to the layer grid by the transpose of bilinear upsampling: hw x NC.

        ``sum_x upsample(a)(x) M(x) = <a, adjoint(M)>`` makes every score that is linear in the activation cheap.
        """
        if grid not in self._adjoint:
            low = torch.zeros(self.n * self.c, 1, *grid, requires_grad=True)
            up = F.interpolate(low, size=(self.h, self.w), mode="bilinear", align_corners=False)
            (up[:, 0] * torch.from_numpy(self.masks.reshape(-1, self.h, self.w))).sum().backward()
            self._adjoint[grid] = low.grad.reshape(self.n * self.c, -1).T.contiguous()
        return self._adjoint[grid]

    def pearson_test(self, maps, values, perms):
        k = maps.shape[1]
        flat = values.reshape(k, -1).double()
        if not self.all_valid or maps.shape[-2:] == (self.h, self.w):
            finite = torch.where(torch.isfinite(flat), flat, torch.zeros_like(flat))
            mean = finite.sum(1) / self.n_valid
            sd = (finite.square().sum(1) / self.n_valid - mean**2).clamp(min=1e-24).sqrt()
            z = (torch.where(torch.isfinite(flat), flat - mean[:, None], torch.zeros_like(flat)) / sd[:, None]).float()
            cross = z.reshape(k * self.n, -1) @ self.flat.reshape(self.n * self.c, -1).T
        else:
            mean, sd = flat.mean(1), flat.std(1, unbiased=False).clamp(min=1e-12)
            z = ((maps.transpose(0, 1).reshape(k, -1).double() - mean[:, None]) / sd[:, None]).float()  # upsampling keeps constants
            cross = z.reshape(k * self.n, -1) @ self.adjoint(tuple(maps.shape[-2:]))
        share = self.area / self.n_valid
        scale = 1 / (self.n_valid * np.sqrt(np.maximum(share * (1 - share), 1e-12)))
        return _result(self.null_sum(cross.reshape(k, self.n, self.n, self.c).numpy(), perms), len(perms), lambda x: x * scale, scale)

    def auc_test(self, reference, values, perms, n_bins):
        """Pixel AUC test and AUPRC. ``reference`` is the torch ``Masks`` of the same cohort."""
        k = values.shape[0]
        ranks, ap = rank_statistics(reference, values.reshape(k, self.n, -1), n_bins)
        ranks = torch.where(ranks > 0, ranks - 0.5, ranks)  # centred ranks keep float32 sums accurate
        if not self.all_valid:
            ranks = ranks * torch.from_numpy(self.valid.reshape(1, self.n, -1))
        cross = (ranks.reshape(k * self.n, -1) @ self.flat.reshape(self.n * self.c, -1).T).reshape(k, self.n, self.n, self.c)
        pos, n = self.area, self.n_valid
        pairs = np.maximum(pos * (n - pos), 1)
        to_auc = lambda total: np.where(pos > 0, ((total + 0.5 * pos) * n - pos**2 / 2) / pairs, 0.5)
        return _result(self.null_sum(cross.numpy(), perms), len(perms), to_auc, n / pairs), ap.numpy()
