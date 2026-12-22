"""Location-calibrated labels (C2): multiple-testing control, unit categories, spatial consistency."""

import numpy as np
import torch

from .concept_bank import CONCEPTS, IS_LABEL

CATEGORIES = ("concept", "location", "unaligned", "degenerate")


def benjamini_hochberg(p):
    """BH-adjusted p-values over all entries of ``p``."""
    flat = np.asarray(p, dtype=np.float64).reshape(-1)
    order = np.argsort(flat)
    adjusted = np.minimum.accumulate((flat[order] * len(flat) / np.arange(1, len(flat) + 1))[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.minimum(adjusted, 1)
    return out.reshape(np.shape(p))


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty_like(adjusted)
    out[order] = np.minimum(adjusted, 1)
    return out


def categorise(test, active_fraction, cfg):
    """Baseline and calibrated label of every unit from a ``NullTest.numpy()`` dictionary (K x C).

    concept      a labelling concept with q < fdr_q and cIoU >= ciou_margin; the label is the one with the highest cIoU
    location     passes the default recipe (IoU >= iou_detector_cutoff) but no concept survives calibration
    degenerate   the activation mask covers more than ``degenerate_fraction`` of the image or nothing at all
    unaligned    everything else
    """
    columns = np.nonzero(IS_LABEL)[0]
    score, corrected, p = (test[key][:, columns] for key in ("score", "corrected", "p"))
    q = np.ones_like(test["p"], dtype=np.float64)
    q[:, columns] = benjamini_hochberg(p)
    q_label = q[:, columns]
    rows = np.arange(len(score))
    naive = score.argmax(1)
    detector = score[rows, naive] >= cfg.iou_detector_cutoff
    significant = q_label < cfg.fdr_q
    passing = significant & (corrected >= cfg.ciou_margin)
    best = np.where(passing, corrected, -np.inf).argmax(1)
    best_fdr = np.where(significant, corrected, -np.inf).argmax(1)
    if active_fraction.ndim == 2:  # area-matched masks differ per concept; a constant unit still covers everything or nothing
        active_fraction = np.median(active_fraction[:, columns], axis=1)
    degenerate = (active_fraction > cfg.degenerate_fraction) | (active_fraction == 0)
    is_concept = passing.any(1) & ~degenerate
    category = np.where(degenerate, "degenerate", np.where(is_concept, "concept", np.where(detector, "location", "unaligned")))
    fdr_only = significant.any(1) & ~degenerate
    category_fdr = np.where(degenerate, "degenerate", np.where(fdr_only, "concept", np.where(detector, "location", "unaligned")))
    names = np.array(CONCEPTS)[columns]
    pick = np.where(is_concept, best, naive)
    return {
        "naive_label": names[naive],
        "naive_iou": score[rows, naive],
        "naive_detector": detector & ~degenerate,
        "category": category,
        "label": np.where(is_concept, names[best], ""),
        "iou": score[rows, pick],
        "null_iou": test["null_mean"][:, columns][rows, pick],
        "ciou": corrected[rows, pick],
        "p": p[rows, pick],
        "q": q_label[rows, pick],
        "category_fdr": category_fdr,
        "label_fdr": np.where(fdr_only, names[best_fdr], ""),
        "max_ciou_label": names[corrected.argmax(1)],
        "max_ciou": corrected.max(1),
    }, q


def spatial_consistency(report_maps, fit_maps):
    """SCI: mean over images of the correlation between a unit's map and its mean map on the fit cohort (K)."""
    mean = fit_maps.mean(0).flatten(1)
    x = report_maps.flatten(2)
    x, mean = x - x.mean(-1, keepdim=True), mean - mean.mean(-1, keepdim=True)
    denominator = x.norm(dim=-1) * mean.norm(dim=-1)
    corr = torch.where(denominator > 1e-8, (x * mean).sum(-1) / denominator.clamp(min=1e-8), torch.full_like(denominator, float("nan")))
    return corr.nanmean(0)


def atlas_maps(masks, n):
    """Atlas pseudo-units: the mean mask of every concept, identical in all ``n`` images (n x C x H x W)."""
    return masks.mean_mask().reshape(1, masks.c, masks.h, masks.w).expand(n, -1, -1, -1).clone()
