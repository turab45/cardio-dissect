"""Permutation-test summaries shared by the alignment and graph statistics."""

import numpy as np


def permutation_z(observed, null):
    """Distance of ``observed`` from the null mean in null standard deviations."""
    return (observed - null.mean()) / (null.std() + 1e-12)


def permutation_p(observed, null, greater=True):
    """One-sided permutation p-value with the +1 correction."""
    extreme = null >= observed if greater else null <= observed
    return (np.sum(extreme) + 1) / (len(null) + 1)


def finite_permutation_test(observed, null):
    """(z, p) over the finite null values; NaN when ``observed`` or every null value is undefined."""
    finite = null[np.isfinite(null)]
    if np.isfinite(observed) and len(finite):
        return permutation_z(observed, finite), permutation_p(observed, finite)
    return np.nan, np.nan
