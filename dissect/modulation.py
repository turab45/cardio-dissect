"""Pathology-modulated detectors (C5): does a unit's alignment with its concept depend on the diagnosis?"""

import numpy as np
import pandas as pd
import torch

from .calibration import benjamini_hochberg
from .concept_bank import CONCEPTS, group_of
from .scoring import pair_cross, weighted_ciou


def modulation_index(inter, act, conc, labels, n_classes):
    """cIoU of every pair on each class for R labelings (R x N): J x R x Y."""
    out = []
    for y in range(n_classes):
        out.append(weighted_ciou(inter, act, conc, torch.as_tensor(labels == y, dtype=torch.float32))[0])
    return torch.stack(out, -1)


def modulate_layer(ctx, report_maps, limits, units, concepts):
    """Class-conditional cIoU and modulation index of the given (unit, concept) pairs, tested by permuting diagnoses.

    ``limits`` holds each pair's activation threshold. The null mask pairing is drawn within each class.
    """
    cfg, cohort = ctx.cfg, ctx.report_cohort
    if not len(units):
        return pd.DataFrame()
    classes = cohort.classes
    rng = np.random.default_rng(cfg.modulation_seed)
    labels = np.stack([cohort.labels, *(rng.permutation(cohort.labels) for _ in range(cfg.n_label_permutations))])
    values, spread = [], []
    for start in range(0, len(units), 64):
        block = slice(start, start + 64)
        pair = pair_cross(ctx.report, report_maps, limits[block], units[block], lambda j, start=start: ctx.report.flat[:, concepts[start + j]], cfg.strict_threshold)
        by_class = modulation_index(*pair, labels, len(classes))
        values.append(by_class[:, 0].numpy())
        spread.append((by_class.amax(-1) - by_class.amin(-1)).numpy())
    values, spread = np.concatenate(values), np.concatenate(spread)
    p = (1 + (spread[:, 1:] >= spread[:, :1] - 1e-7).sum(1)) / (1 + cfg.n_label_permutations)
    names = np.array(CONCEPTS)[concepts]
    out = pd.DataFrame({"unit": units, "concept": names, "group": [group_of(name) for name in names], "mi": spread[:, 0], "null_mi": spread[:, 1:].mean(1), "class_max": np.array(classes)[values.argmax(1)], "class_min": np.array(classes)[values.argmin(1)], "p": p, "q": benjamini_hochberg(p)})
    for y, name in enumerate(classes):
        out[f"ciou_{name}"] = values[:, y]
    return out
