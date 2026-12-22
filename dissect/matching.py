"""Stability across seeds (C5): one-to-one matching of units by activation correlation."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def correlation(a, b):
    """Pearson correlation between every unit of ``a`` and of ``b`` (N x K x h x w) over images and positions."""
    flat = [x.transpose(0, 1).flatten(1).double() for x in (a, b)]
    centred = [x - x.mean(1, keepdim=True) for x in flat]
    unit = [x / x.norm(dim=1, keepdim=True).clamp(min=1e-12) for x in centred]
    return (unit[0] @ unit[1].T).numpy()


def match_units(a, b):
    """Hungarian matching that maximises the summed correlation; returns partner of each unit of ``a`` and r."""
    r = correlation(a, b)
    rows, columns = linear_sum_assignment(-r)
    return columns[np.argsort(rows)], r[np.sort(rows), columns[np.argsort(rows)]]


def match_table(a, b, units_a, units_b):
    """Matched pairs with the area-mode label and category on both sides."""
    partner, r = match_units(a, b)
    other = units_b.iloc[partner].reset_index(drop=True)
    return pd.DataFrame({"unit": np.arange(len(partner)), "partner": partner, "r": r, "category": units_a["area_category"], "partner_category": other["area_category"], "label": units_a["area_label"], "partner_label": other["area_label"], "naive_label": units_a["area_naive_label"], "partner_naive_label": other["area_naive_label"]})


__all__ = ["correlation", "match_table", "match_units"]
