"""Single vs combined encoding (C4): one linear combination of units per concept, with an L1 path."""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .concept_bank import CONCEPTS, IS_LABEL, group_of
from .native import pack
from .thresholds import area_matched


def fit_path(X, Y, lambdas, iterations=300):
    """Balanced logistic regression with L1 penalty by FISTA.

    X is n x K (standardised), Y n x C soft targets in [0, 1]. The positive class is weighted by neg/pos as in Net2Vec
    and the loss of each concept is normalised by its total weight. FISTA is used instead of Adam because it gives
    exact zeros, which the count of units needs. Returns weights L x K x C and biases L x C.
    """
    n, k = X.shape
    pos = Y.sum(0)
    neg = n - pos
    wp, wn = (neg / pos.clamp(min=1e-6)) * Y / (2 * neg), (1 - Y) / (2 * neg)
    X1 = torch.cat([X, torch.ones(n, 1)], 1)
    v = torch.ones(k + 1, Y.shape[1])
    for _ in range(20):  # largest eigenvalue of the weighted Gram matrix of each concept
        v = v / v.norm(dim=0)
        v = X1.T @ ((wp + wn) * (X1 @ v))
    step = 1 / (0.25 * 1.2 * v.norm(dim=0)).clamp(min=1e-8)
    L, C = len(lambdas), Y.shape[1]
    step = step.repeat(L)
    shrink = torch.as_tensor(lambdas, dtype=torch.float32).repeat_interleave(C) * step
    wp, wn = wp.repeat(1, L), wn.repeat(1, L)
    W = torch.zeros(k + 1, L * C)
    Z, momentum = W.clone(), 1.0
    for _ in range(iterations):
        prob = torch.sigmoid(X1 @ Z)
        new = Z - step * (X1.T @ (wn * prob - wp * (1 - prob)))
        new[:-1] = new[:-1].sign() * (new[:-1].abs() - shrink).clamp(min=0)
        following = (1 + (1 + 4 * momentum**2) ** 0.5) / 2
        Z = new + (momentum - 1) / following * (new - W)
        W, momentum = new, following
    W = W.reshape(k + 1, L, C).permute(1, 0, 2)
    return W[:, :-1], W[:, -1]


def resize(maps, grid):
    if maps.shape[-1] == grid:
        return maps
    return F.adaptive_avg_pool2d(maps, grid) if maps.shape[-1] > grid else F.interpolate(maps, size=(grid, grid), mode="bilinear", align_corners=False)


def combination_maps(maps, weight, bias):
    """N x C x h x w maps of one weight matrix K x C."""
    return torch.einsum("nkhw,kc->nchw", maps, weight) + bias[None, :, None, None]


def probe_layer(ctx, fit_maps, report_maps, scores):
    """Compare the best single unit and the best combination per concept under the same area-matched scoring.

    Probes are trained on 80% of the fit patients; the penalty and the threshold are chosen on the other 20%, and
    the report cohort is used only for the final score. The best single unit is the one with the highest cIoU on the
    whole fit cohort.
    """
    cfg = ctx.cfg
    order = np.random.default_rng(cfg.probe_seed).permutation(ctx.fit.n)
    held = round(cfg.probe_val_fraction * ctx.fit.n)
    val, train = np.sort(order[:held]), np.sort(order[held:])
    mean, sd = fit_maps[train].mean((0, 2, 3), keepdim=True), fit_maps[train].std((0, 2, 3), keepdim=True).clamp(min=1e-6)
    fit_z, report_z = (fit_maps - mean) / sd, (report_maps - mean) / sd
    grid = int(np.clip(fit_maps.shape[-1], cfg.probe_min_grid, cfg.probe_max_grid))
    X = resize(fit_z[train], grid).permute(0, 2, 3, 1).reshape(-1, fit_z.shape[1])
    Y = F.adaptive_avg_pool2d(torch.from_numpy(ctx.fit.masks[train]).float(), grid).permute(0, 2, 3, 1).reshape(-1, ctx.fit.c)
    W, b = fit_path(X, Y, cfg.probe_l1_grid, cfg.probe_iterations)

    concept_val = torch.from_numpy(ctx.fit.masks[val])
    val_iou, limits = [], []
    for w, bias in zip(W, b):
        values = F.interpolate(combination_maps(fit_z[val], w, bias), size=(ctx.fit.h, ctx.fit.w), mode="bilinear", align_corners=False)
        limit = area_matched(values.transpose(0, 1)[:, :, ::2, ::2], float(ctx.fit.valid[val][:, ::2, ::2].sum()), ctx.fractions).diagonal()
        active = values > limit[None, :, None, None]
        val_iou.append((active & concept_val).sum((0, 2, 3)) / (active | concept_val).sum((0, 2, 3)).clamp(min=1))
        limits.append(limit)
    val_iou, limits = torch.stack(val_iou).numpy(), torch.stack(limits).numpy()
    count = (W != 0).sum(1).numpy()  # L x C active units
    best = val_iou.argmax(0)
    enough = val_iou >= 0.9 * val_iou.max(0)
    needed = np.where(enough, count, np.iinfo(int).max).min(0)

    def evaluate(index):
        """Null test of one combination per concept (``index`` picks the penalty of each)."""
        columns = np.arange(ctx.report.c)
        w, bias = W[index, :, columns].T, b[index, columns]
        values = ctx.report.upsample(combination_maps(report_z, w, bias)).numpy()
        area = ctx.report.area_test(pack(values, limits[index, columns], True)[None], ctx.permutations)
        half = ctx.report.area_test(pack(values, np.zeros(ctx.report.c), True)[None], ctx.permutations)
        return {key: value[0] for key, value in area.items()}, {key: value[0] for key, value in half.items()}

    chosen, sigmoid = evaluate(best)
    full, _ = evaluate(np.zeros_like(best))
    single = scores.arrays["fit_ciou_area"].argmax(0)
    area = scores.tests["area"]
    columns = np.arange(ctx.report.c)
    table = pd.DataFrame({
        "concept": CONCEPTS, "group": [group_of(name) for name in CONCEPTS], "n_units": W.shape[1],
        "single_unit": single, "single_iou": area["score"][single, columns], "single_ciou": area["corrected"][single, columns], "single_p": area["p"][single, columns],
        "combined_iou": chosen["score"], "combined_ciou": chosen["corrected"], "combined_p": chosen["p"], "combined_null_iou": chosen["null_mean"],
        "unpenalised_iou": full["score"], "unpenalised_ciou": full["corrected"], "sigmoid_iou": sigmoid["score"], "sigmoid_ciou": sigmoid["corrected"],
        "penalty": np.array(cfg.probe_l1_grid)[best], "units_used": count[best, columns], "units_for_90": needed, "val_iou": val_iou.max(0),
    })
    return table[IS_LABEL].reset_index(drop=True)


__all__ = ["combination_maps", "fit_path", "probe_layer"]
