"""Functional relations R, semantic similarity Q and their alignment (Sections 3.1-3.2)."""

from typing import NamedTuple

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

from .permutation import permutation_p, permutation_z


class Alignment(NamedTuple):
    """r_align with its permutation z-score and one-sided p-value."""

    r: float
    z: float
    p: float


def pooled_activations(activations):
    """a_i(x_t) (Eq. 1): spatial average of each activation map, ``N x K``."""
    return torch.mean(activations, dim=(2, 3)).numpy()


def coactivation_matrix(activations):
    """R (Eq. 3): Spearman correlation of pooled activations across inputs, zero diagonal.

    Constant neurons have zero correlation with every other neuron.
    """
    pooled = pooled_activations(activations)
    if pooled.shape[0] < 2:
        raise ValueError("Coactivation requires at least two inputs.")
    ranks = rankdata(pooled, axis=0)
    ranks -= ranks.mean(axis=0)
    norms = np.linalg.norm(ranks, axis=0)
    ranks = np.divide(ranks, norms, out=np.zeros_like(ranks), where=norms > 0)
    R = np.clip(ranks.T @ ranks, -1, 1)
    np.fill_diagonal(R, 0.0)
    return R


def labelled_submatrix(matrix, labelled):
    """Rows and columns of ``matrix`` restricted to the labelled neurons I."""
    index = np.flatnonzero(labelled)
    return matrix[np.ix_(index, index)]


def semantic_similarity(profiles):
    """Q (Eq. 4): cosine similarity between concept profiles (rows of ``profiles``)."""
    unit = profiles.astype(np.float64).copy()
    unit /= np.linalg.norm(unit, axis=1, keepdims=True) + 1e-12
    return unit @ unit.T


def alignment(R, Q, n_perm=1000, seed=7):
    """r_align (Definition 4): Spearman(max(R_ij, 0), Q_ij) over pairs i < j of the same neurons.

    The null distribution permutes the neurons of Q jointly over rows and columns
    (Mantel test); z and p compare r with it.
    """
    R = np.clip(R, 0, None)
    pairs = np.triu_indices(R.shape[0], 1)
    r = spearmanr(R[pairs], Q[pairs])[0]
    rng = np.random.default_rng(seed)
    null = np.nan_to_num(np.array([spearmanr(R[pairs], Q[np.ix_(perm, perm)][pairs])[0] for perm in (rng.permutation(R.shape[0]) for _ in range(n_perm))]))
    return Alignment(r, permutation_z(r, null), permutation_p(r, null))
