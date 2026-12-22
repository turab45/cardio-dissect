"""Metric audit (C3): synthetic units with a known concept, scored by every metric at every layer resolution."""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from .concept_bank import CONCEPTS, INDEX, IS_LABEL, PARENT, group_of
from .scoring import score_units

METRICS = ("iou", "ciou", "iou_area", "ciou_area", "boundary", "auc", "auc_calibrated", "auprc", "pearson", "pearson_calibrated")


def oracle_maps(masks, grid, sigma, noise, rng):
    """Concept masks N x C x H x W -> layer grid -> Gaussian blur -> noise relative to each map's SD."""
    maps = F.adaptive_avg_pool2d(torch.from_numpy(masks).float(), grid).numpy() if grid != masks.shape[-1] else masks.astype(np.float32)
    if sigma:
        maps = ndi.gaussian_filter(maps, (0, 0, sigma, sigma))
    return torch.from_numpy((maps + noise * maps.std((2, 3), keepdims=True) * rng.standard_normal(maps.shape)).astype(np.float32))


def metric_scores(scores):
    """Every audited metric as a K x C array from one ``LayerScores``."""
    t = scores.tests
    return {"iou": t["base"]["score"], "ciou": t["base"]["corrected"], "iou_area": t["area"]["score"], "ciou_area": t["area"]["corrected"], "boundary": t["boundary"]["score"], "auc": t["auc"]["score"], "auc_calibrated": t["auc"]["corrected"], "auprc": scores.arrays["auprc"], "pearson": t["pearson"]["score"], "pearson_calibrated": t["pearson"]["corrected"]}


def audit_rows(scores, setting):
    """Recovery and hierarchy tests of every labelling concept's oracle under one corruption setting."""
    children = {name: [INDEX[c] for c, parent in PARENT.items() if parent == name] for name in CONCEPTS}
    rows = []
    for metric, values in metric_scores(scores).items():
        for c in np.nonzero(IS_LABEL)[0]:
            name = CONCEPTS[c]
            score = values[c]
            best = np.nonzero(IS_LABEL)[0][score[IS_LABEL].argmax()]
            # ties (e.g. a metric at its ceiling for several concepts) do not count as a pass
            row = {**setting, "metric": metric, "concept": name, "group": group_of(name), "recovered": bool(best == c), "best": CONCEPTS[best], "score": score[c], "margin": score[c] - np.delete(np.where(IS_LABEL, score, -np.inf), c).max()}
            row["too_general_pass"] = bool(score[c] > score[INDEX[PARENT[name]]]) if name in PARENT else np.nan
            row["too_specific_pass"] = bool(score[c] > score[children[name]].max()) if children[name] else np.nan
            rows.append(row)
    return rows


def run_oracle(ctx):
    """Tables of oracle units and of atlas pseudo-units (the same mean mask in every image)."""
    cfg = ctx.cfg
    rows, atlas = [], []
    mean = np.broadcast_to(ctx.fit.masks.mean(0, dtype=np.float32), ctx.fit.masks.shape), np.broadcast_to(ctx.fit.masks.mean(0, dtype=np.float32), ctx.report.masks.shape)
    for grid in cfg.oracle_grids:
        for sigma in cfg.oracle_blur_sigma:
            for noise in cfg.oracle_noise:
                rng = np.random.default_rng(cfg.oracle_seed)
                maps = [oracle_maps(masks, grid, sigma, noise, rng) for masks in (ctx.fit.masks, ctx.report.masks)]
                rows += audit_rows(score_units(ctx, *maps, sweep=False), {"grid": grid, "sigma": sigma, "noise": noise})
                print(f"  oracle grid={grid} sigma={sigma} noise={noise} done", flush=True)
        rng = np.random.default_rng(cfg.oracle_seed)
        scores = score_units(ctx, *(oracle_maps(np.ascontiguousarray(masks), grid, 0, 0, rng) for masks in mean), sweep=False)
        for metric, values in metric_scores(scores).items():
            test = {"iou": "base", "ciou": "base", "iou_area": "area", "ciou_area": "area", "boundary": "boundary", "auc": "auc", "auc_calibrated": "auc", "pearson": "pearson", "pearson_calibrated": "pearson"}.get(metric)
            atlas += [{"grid": grid, "metric": metric, "concept": CONCEPTS[c], "score": values[c, c], "p": scores.tests[test]["p"][c, c] if test else np.nan} for c in np.nonzero(IS_LABEL)[0]]
    return pd.DataFrame(rows), pd.DataFrame(atlas)
