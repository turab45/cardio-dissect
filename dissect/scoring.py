"""Score every unit of a layer against every concept: baseline, calibration, metric and threshold sweeps."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from .calibration import categorise, spatial_consistency
from .concept_bank import CONCEPTS, IS_LABEL
from .native import PackedMasks, pack, permutation_indices, popcounts
from .scores import Masks, chance_corrected
from .thresholds import activation_ranges, area_matched, saturation_safe, unit_quantile

CPU = torch.device("cpu")


class Context:
    """Both cohorts and the permutations of one dataset, shared by all models."""

    def __init__(self, fit, report, cfg):
        self.cfg = cfg
        self.fit_cohort, self.report_cohort = fit, report
        self.fit = PackedMasks(fit.bank.masks, fit.valid, cfg.border_band_px)
        self.report = PackedMasks(report.bank.masks, report.valid, cfg.border_band_px)
        self.permutations = permutation_indices(report.strata, cfg.n_permutations, cfg.permutation_seed)
        self.fractions = np.maximum(self.fit.area / self.fit.n_valid, 1e-6)
        self._reference = None

    @property
    def reference(self):
        """Torch ``Masks`` of the report cohort (pixel patterns for AUPRC)."""
        if self._reference is None:
            self._reference = Masks(self.report.masks, self.report.valid, CPU)
        return self._reference


@dataclass
class LayerScores:
    """``tests[name]`` holds K x C arrays of a permutation test; ``arrays`` everything else that is per unit."""

    tests: dict
    arrays: dict
    active: dict = field(default_factory=dict)  # fraction of pixels above threshold per test


def area_bits(values, limits, strict):
    """One activation mask per (unit, concept): K x C x N x words."""
    return np.stack([pack(values, limits[:, c], strict) for c in range(limits.shape[1])], 1)


def score_units(ctx, fit_maps, report_maps, sweep=True, metrics=True):
    """Fit thresholds on ``fit_maps`` and score ``report_maps`` (both N x K x h x w) against all concepts.

    Tests: ``base`` (default quantile), ``area`` (area-matched) and ``pearson``; with ``metrics`` also ``auc`` and
    ``boundary``; with ``sweep`` also ``q<value>`` and ``range<r>``.
    """
    cfg, fit, report, perms, strict = ctx.cfg, ctx.fit, ctx.report, ctx.permutations, ctx.cfg.strict_threshold
    quantiles = unit_quantile(fit_maps, cfg.quantile_grid).float()
    quantiles = (saturation_safe(quantiles, fit_maps) if strict else quantiles).numpy()
    ranges = activation_ranges(fit_maps, cfg.n_activation_ranges).numpy() if sweep else None
    base = cfg.quantile_grid.index(cfg.alpha)
    parts, active, arrays = {}, {}, {}

    def keep(name, test, fraction=None):
        parts.setdefault(name, []).append(test)
        if fraction is not None:
            active.setdefault(name, []).append(fraction)

    def collect(name, value):
        arrays.setdefault(name, []).append(value)

    for units in np.array_split(np.arange(fit_maps.shape[1]), max(1, -(-fit_maps.shape[1] // cfg.unit_chunk))):
        fit_values = fit.upsample(fit_maps[:, units])
        # every second pixel in each direction is enough for the quantiles of maps upsampled at least four-fold
        limits = area_matched(fit_values[:, :, ::2, ::2], float(fit.valid[:, ::2, ::2].sum()), ctx.fractions).numpy()
        fit_values = fit_values.numpy()
        observed, _ = fit.matched(pack(fit_values, quantiles[units, base], strict))
        observed_area, expected_area = fit.matched(area_bits(fit_values, limits, strict), paired=True)
        collect("area_thresholds", limits)
        collect("fit_iou", observed)
        collect("fit_iou_area", observed_area)
        collect("fit_ciou_area", chance_corrected(torch.from_numpy(observed_area), torch.from_numpy(expected_area)).numpy())
        del fit_values

        tensor = report.upsample(report_maps[:, units])
        values = tensor.numpy()
        for i, q in enumerate(cfg.quantile_grid):
            if i == base or sweep:
                bits = pack(values, quantiles[units, i], strict)
                keep("base" if i == base else f"q{q:g}", report.iou_test(bits, perms), popcounts(bits).sum(1) / report.n_valid)
                if i == base and metrics:
                    keep("boundary", report.iou_test(bits, perms, borders=True))
        bits = area_bits(values, limits, strict)
        keep("area", report.area_test(bits, perms), popcounts(bits).sum(2) / report.n_valid)
        if sweep:
            above = [pack(values, ranges[units, r], True) for r in range(cfg.n_activation_ranges + 1)]
            for r in range(cfg.n_activation_ranges):
                bits = above[r] & ~above[r + 1]
                keep(f"range{r}", report.iou_test(bits, perms), popcounts(bits).sum(1) / report.n_valid)
        keep("pearson", report.pearson_test(report_maps[:, units], tensor, perms))
        if metrics:
            test, ap = report.auc_test(ctx.reference, tensor, perms, cfg.auc_bins)
            keep("auc", test)
            collect("auprc", ap)
    tests = {name: {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]} for name, chunks in parts.items()}
    arrays = {name: np.concatenate(chunks) for name, chunks in arrays.items()} | {"quantiles": quantiles}
    if ranges is not None:
        arrays["ranges"] = ranges
    return LayerScores(tests, arrays, {name: np.concatenate(chunks) for name, chunks in active.items()})


def unit_table(scores, fit_maps, report_maps, cfg):
    """One row per unit: labels, scores and categories at the default and at the area-matched threshold, and per metric."""
    base, q_base = categorise(scores.tests["base"], scores.active["base"], cfg)
    area, q_area = categorise(scores.tests["area"], scores.active["area"], cfg)
    table = pd.DataFrame({"unit": np.arange(len(base["naive_label"])), **base, **{f"area_{key}": value for key, value in area.items()}})
    table["active_fraction"] = scores.active["base"]
    table["sci"] = spatial_consistency(report_maps, fit_maps).cpu().numpy()
    table["fit_best_unit_iou"] = scores.arrays["fit_iou"][:, IS_LABEL].max(1)
    names = np.array(CONCEPTS)[IS_LABEL]
    for metric in ("auc", "pearson", "boundary"):
        if metric in scores.tests:
            table[f"{metric}_label"] = names[scores.tests[metric]["score"][:, IS_LABEL].argmax(1)]
    if "auprc" in scores.arrays:
        table["auprc_label"] = names[scores.arrays["auprc"][:, IS_LABEL].argmax(1)]
    return table, {"base": q_base, "area": q_area}


def sweep_table(scores, cfg):
    """Detector counts and labels at every threshold rule (default recipe and calibrated)."""
    rows, labels = [], {}
    for name, test in scores.tests.items():
        if name in ("auc", "pearson", "boundary"):
            continue
        units, _ = categorise(test, scores.active[name], cfg)
        key = f"q{cfg.alpha:g}" if name == "base" else name
        labels[key] = units
        rows.append({"threshold": key, "n_units": len(units["category"]), "naive_detectors": int(units["naive_detector"].sum()), **{f"n_{category}": int((units["category"] == category).sum()) for category in ("concept", "location", "unaligned", "degenerate")}, "n_concept_fdr": int((units["category_fdr"] == "concept").sum())})
    return pd.DataFrame(rows), labels


def stability_table(labels, cfg):
    """Agreement between neighbouring quantiles: Jaccard of the detector sets and share of common detectors whose label changes."""
    rows = []
    keys = [f"q{q:g}" for q in cfg.quantile_grid] + ["area"]
    pairs = [*zip(keys[:-2], keys[1:-1]), (f"q{cfg.alpha:g}", "area")]
    for a, b in pairs:
        for rule, member, label in (("naive", "naive_detector", "naive_label"), ("calibrated", "category", "label")):
            first, second = labels[a], labels[b]
            in_a, in_b = ((x[member] if rule == "naive" else x[member] == "concept") for x in (first, second))
            both, either = in_a & in_b, in_a | in_b
            changed = first[label] != second[label]
            rows.append({"from": a, "to": b, "rule": rule, "detectors_from": int(in_a.sum()), "detectors_to": int(in_b.sum()), "jaccard": both.sum() / either.sum() if either.any() else np.nan, "label_change": changed[both].mean() if both.any() else np.nan})
    return pd.DataFrame(rows)


def pair_cross(masks, maps, thresholds, units, concept_masks, strict=True, chunk=16):
    """Cross-patient intersections for chosen (unit, concept) pairs: ``inter`` J x N x N, ``act`` J x N, ``conc`` J x N.

    ``concept_masks(j)`` returns the N x P float mask of pair j.
    """
    inter, acts, concs = [], [], []
    for start in range(0, len(units), chunk):
        index = torch.as_tensor(np.asarray(units[start : start + chunk]))
        values = masks.upsample(maps[:, index]).flatten(2)
        limit = torch.as_tensor(np.asarray(thresholds[start : start + chunk]), dtype=torch.float32)[:, None, None]
        active = (values > limit if strict else values >= limit).float()
        concept = torch.stack([concept_masks(j) for j in range(start, start + len(index))])
        inter.append(active @ concept.transpose(1, 2))
        acts.append(active.sum(2))
        concs.append(concept.sum(2))
    return torch.cat(inter), torch.cat(acts), torch.cat(concs)


def weighted_ciou(inter, act, conc, weights, same_patient=True):
    """cIoU of J pairs for W patient weightings (W x N) with the null expectation in closed form: J x W.

    The expected intersection pairs every image with every mask of the same weighted cohort. With
    ``same_patient=False`` (bootstrap) an image is never paired with its own mask, because resampling duplicates patients.
    """
    total = weights.sum(1)
    matched = torch.einsum("jtt,wt->jw", inter, weights)
    a, m = act @ weights.T, conc @ weights.T
    crossed = torch.einsum("wt,jts,ws->jw", weights, inter, weights)
    if same_patient:
        expected = crossed / total
    else:
        own = weights.square()
        pairs = total**2 - own.sum(1)
        expected = (crossed - torch.einsum("jtt,wt->jw", inter, own)) / pairs * total
    observed = matched / (a + m - matched).clamp(min=1)
    null = expected / (a + m - expected).clamp(min=1)
    return chance_corrected(observed, null), observed


def bootstrap_ciou(ctx, maps, thresholds, units, concepts):
    """95% patient-bootstrap interval of the cIoU of each (unit, concept) pair."""
    if not len(units):
        return np.empty((0, 2))
    n = ctx.report.n
    rng = np.random.default_rng(ctx.cfg.bootstrap_seed)
    weights = torch.as_tensor(rng.multinomial(n, np.full(n, 1 / n), ctx.cfg.n_bootstrap), dtype=torch.float32)
    inter, act, conc = pair_cross(ctx.report, maps, thresholds, units, lambda j: ctx.report.flat[:, concepts[j]], ctx.cfg.strict_threshold)
    samples = torch.cat([weighted_ciou(i, a, m, weights, same_patient=False)[0] for i, a, m in zip(inter.split(64), act.split(64), conc.split(64))])
    return torch.quantile(samples, torch.tensor([0.025, 0.975]), dim=1).T.numpy()
