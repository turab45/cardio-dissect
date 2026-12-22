"""Compositional labels (C4): the best formula of up to three adjacent concepts per unit.

Pixels fall into a few hundred distinct concept combinations, so the IoU of a unit with *any* formula follows from the
unit's pixel count per combination. All formulas are scored exhaustively, which contains every result of a beam search.
"""

from itertools import product

import numpy as np
import pandas as pd
import torch

from .concept_bank import ADJACENT, CONCEPTS, INDEX, IS_LABEL
from .scores import Masks
from .scoring import CPU, pair_cross, weighted_ciou

OPERATORS = {"AND": np.logical_and, "OR": np.logical_or, "AND NOT": lambda a, b: a & ~b}


def evaluate(formula, members):
    """Truth value of ``formula`` = (c0, (op, c1), (op, c2)) for every row of ``members`` (... x C)."""
    out = members[..., formula[0]]
    for op, concept in formula[1:]:
        out = OPERATORS[op](out, members[..., concept])
    return out


def text(formula):
    out = CONCEPTS[formula[0]]
    for i, (op, concept) in enumerate(formula[1:]):
        out = f"({out}) {op} {CONCEPTS[concept]}" if i else f"{out} {op} {CONCEPTS[concept]}"
    return out


def enumerate_formulas(members, max_length=3):
    """Distinct formulas of length 2..max_length over adjacent concepts, and their truth table (F x patterns).

    Formulas that are empty or equal to a shorter formula on the fit cohort are dropped.
    """
    neighbours = {c: [] for c in range(len(CONCEPTS))}
    for a, b in map(tuple, ADJACENT):
        neighbours[INDEX[a]].append(INDEX[b])
        neighbours[INDEX[b]].append(INDEX[a])
    seen = {members[:, c].tobytes() for c in range(members.shape[1])} | {np.zeros(len(members), bool).tobytes()}
    formulas, tables = [], []
    frontier = [(c,) for c in np.nonzero(IS_LABEL)[0]]
    for _ in range(max_length - 1):
        following = []
        for formula in frontier:
            used = {formula[0], *(c for _, c in formula[1:])}
            table = evaluate(formula, members)
            for concept, op in product(sorted({n for c in used for n in neighbours[c]} - used), OPERATORS):
                new = OPERATORS[op](table, members[:, concept])
                key = new.tobytes()
                if key not in seen:
                    seen.add(key)
                    following.append((*formula, (op, concept)))
                    tables.append(new)
        formulas += following
        frontier = following
    return formulas, np.stack(tables)


class FormulaBank:
    def __init__(self, ctx):
        self.masks = Masks(ctx.fit.masks, ctx.fit.valid, CPU)
        self.formulas, self.table = enumerate_formulas(self.masks.members.numpy(), ctx.cfg.max_length)
        self.area = torch.from_numpy(self.table).float() @ self.masks.pattern_area


def compose_layer(ctx, bank, fit_maps, report_maps, scores, units):
    """Best formula of each unit in ``units`` at its default threshold, chosen on fit and tested on report patients.

    ``kept`` marks formulas whose cIoU exceeds that of the unit's best single concept by ``ciou_margin``.
    """
    cfg = ctx.cfg
    limits = scores.arrays["quantiles"][:, cfg.quantile_grid.index(cfg.alpha)]
    table, chosen = torch.from_numpy(bank.table).float(), []
    for chunk in np.array_split(units, max(1, -(-len(units) // cfg.unit_chunk))):
        values = bank.masks.upsample(fit_maps[:, chunk])
        counts = bank.masks.pattern_counts(values, torch.from_numpy(limits[chunk])[:, None], cfg.strict_threshold)[:, 0]
        inter = counts @ table.T
        score = inter / (counts.sum(1, keepdim=True) + bank.area - inter).clamp(min=1)
        best = score.max(1)
        chosen += list(zip(chunk.tolist(), best.indices.tolist(), best.values.tolist()))
    if not chosen:
        return pd.DataFrame()
    fit_single = np.where(IS_LABEL, scores.arrays["fit_iou"], -1)
    single = np.array([fit_single[unit].argmax() for unit, _, _ in chosen])
    members = ctx.report.masks.transpose(0, 2, 3, 1).reshape(ctx.report.n, -1, ctx.report.c)
    cache = {}

    def formula_mask(j):
        index = chosen[j][1]
        if index not in cache:
            cache[index] = torch.from_numpy(evaluate(bank.formulas[index], members).astype(np.float32))
        return cache[index]

    unit = np.array([row[0] for row in chosen])
    inter, act, conc = pair_cross(ctx.report, report_maps, limits[unit], unit, formula_mask, cfg.strict_threshold)
    ciou, iou = (value[:, 0].numpy() for value in weighted_ciou(inter, act, conc, torch.ones(1, ctx.report.n)))
    base = scores.tests["base"]
    out = pd.DataFrame({"unit": unit, "formula": [text(bank.formulas[row[1]]) for row in chosen], "length": [len(bank.formulas[row[1]]) for row in chosen], "fit_iou": [row[2] for row in chosen], "fit_single_iou": fit_single[unit, single], "iou": iou, "ciou": ciou, "single": np.array(CONCEPTS)[single], "single_iou": base["score"][unit, single], "single_ciou": base["corrected"][unit, single]})
    out["gain"] = out["ciou"] - out["single_ciou"]
    out["kept"] = out["gain"] >= cfg.ciou_margin
    return out
