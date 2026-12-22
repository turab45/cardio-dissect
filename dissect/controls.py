"""Controls for the last stage: does the unit's own map move with the image, and does its label survive a null within diagnoses?

1. ``motion_test``. ``shift.py`` compares a unit with its *concept*, so a unit that tracks tissue beside the heart looks as if it
   "stays". Here each map is compared with itself: after a translation of the image by a whole number of grid cells the map of a
   unit that responds to image content is the translated map, and the map of a unit with a fixed position is the old map.
2. Null within diagnoses. A centred blob that fires only in patients with large ventricles beats the ordinary null for "LV", although it
   localises nothing within a patient group. Pairing images only with masks of patients with the same diagnosis (and vendor) removes this.
3. ``perfect_unit_modulation``. Large structures are easier to hit on a coarse grid, so even a perfect unit aligns better in some diagnoses.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .calibration import categorise
from .concept_bank import IS_LABEL
from .modulation import modulate_layer
from .native import pack, permutation_indices
from .scoring import area_bits
from .shift import directions, translate
from .thresholds import area_matched


def motion_test(maps, moved, cells, n_boot=1000, seed=0):
    """Motion index of every unit: +1 the map moves with the image, -1 it stays where it was, 0 neither fits better.

    ``moved[i]`` are the maps of the images translated by ``cells[i]`` grid cells. Cells filled by the translation are ignored. The index is
    (stay - move) / (stay + move) with the squared errors of the two predictions, summed over patients, cells and directions.
    """
    n, k = maps.shape[:2]
    stay, move = torch.zeros(n, k, dtype=torch.float64), torch.zeros(n, k, dtype=torch.float64)
    for new, (dy, dx) in zip(moved, cells):
        inside = translate(torch.ones(maps.shape[-2:]), dy, dx)
        stay += ((new - maps) ** 2 * inside).double().sum((2, 3))
        move += ((new - translate(maps, dy, dx)) ** 2 * inside).double().sum((2, 3))
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), n_boot)
    weights = np.concatenate([np.ones((1, n)), weights])
    with np.errstate(invalid="ignore", divide="ignore"):
        stay, move = weights @ stay.numpy(), weights @ move.numpy()
        index = (stay - move) / (stay + move)
    silent = ~np.isfinite(index[0])
    low, high = np.quantile(np.nan_to_num(index[1:]), [0.025, 0.975], axis=0)
    verdict = np.where(silent, "silent", np.where(low > 0, "moves", np.where(high < 0, "stays", "undecided")))
    return {"motion": index[0], "motion_lo": low, "motion_hi": high, "motion_verdict": verdict}


def diagnosis_strata(cohort):
    """Permutation strata that combine the existing strata (vendor) with the diagnosis."""
    return np.unique(np.stack([np.asarray(cohort.strata), np.asarray(cohort.labels)]), axis=1, return_inverse=True)[1].reshape(-1)


def within_diagnosis(ctx, report_maps, scores):
    """Categories and labels of all units under the null within diagnoses, at the default and the area-matched threshold."""
    cfg, report = ctx.cfg, ctx.report
    perms = permutation_indices(diagnosis_strata(ctx.report_cohort), cfg.n_permutations, cfg.permutation_seed)
    quantiles, limits = scores.arrays["quantiles"][:, cfg.quantile_grid.index(cfg.alpha)], scores.arrays["area_thresholds"]
    parts = {"base": [], "area": []}
    for units in np.array_split(np.arange(report_maps.shape[1]), max(1, -(-report_maps.shape[1] // cfg.unit_chunk))):
        values = report.upsample(report_maps[:, units]).numpy()
        parts["base"].append(report.iou_test(pack(values, quantiles[units], cfg.strict_threshold), perms))
        parts["area"].append(report.area_test(area_bits(values, limits[units], cfg.strict_threshold), perms))
    out = {}
    for mode, prefix in (("base", "within_"), ("area", "within_area_")):
        test = {key: np.concatenate([part[key] for part in parts[mode]]) for key in parts[mode][0]}
        table, _ = categorise(test, scores.active[mode], cfg)
        out |= {f"{prefix}{key}": table[key] for key in ("category", "category_fdr", "label", "ciou", "p", "q")}
    return out


def control_table(ctx, extract, report_maps, scores):
    """``controls.csv``: one row per unit."""
    size = ctx.report_cohort.images.shape[-1]
    step = ctx.cfg.shift_px * report_maps.shape[-1] / size
    if step != int(step):
        raise ValueError(f"a shift of {ctx.cfg.shift_px} px is not a whole number of {report_maps.shape[-1]}-cell grid steps")
    pixels = directions(ctx.cfg.shift_px)
    moved = [extract(translate(ctx.report_cohort.images, *step_px)) for step_px in pixels]
    motion = motion_test(report_maps, moved, directions(int(step)), seed=ctx.cfg.bootstrap_seed)
    return pd.DataFrame({"unit": np.arange(report_maps.shape[1]), **motion, **within_diagnosis(ctx, report_maps, scores)})


def perfect_unit_modulation(ctx, grid=6):
    """Class-conditional cIoU of units that are the concept masks themselves, averaged to the grid of the last stage."""
    fit, report = (F.adaptive_avg_pool2d(torch.from_numpy(masks.masks).float(), grid) for masks in (ctx.fit, ctx.report))
    limits = area_matched(ctx.fit.upsample(fit)[:, :, ::2, ::2], float(ctx.fit.valid[:, ::2, ::2].sum()), ctx.fractions).numpy()
    concepts = np.nonzero(IS_LABEL)[0]
    return modulate_layer(ctx, report, limits[concepts, concepts], concepts, concepts)


__all__ = ["control_table", "diagnosis_strata", "motion_test", "perfect_unit_modulation", "within_diagnosis"]
