"""Neuron-concept associations: activation masks, concept profiles S and vocabularies (Section 3.1).

Concepts are the anatomy x phase labels of the phase-encoded segmentation (see
``phase_encode``): column j of S is label j, so column 0 (background) is never
associated and stays zero. The anatomy and phase vocabularies are derived from the
six anatomy x phase columns by summing their IoUs (Appendix B, Table 4).
"""

import json
from collections import Counter

import numpy as np
import torch

STRUCTURES = ("RV", "MYO", "LV")
PHASES = ("ED", "ES")


def joint_column(structure, phase):
    """Column of S (= phase-encoded label) of ``structure`` at ``phase``: 1-3 at ED, 4-6 at ES."""
    return 1 + len(STRUCTURES) * PHASES.index(phase) + STRUCTURES.index(structure)


# Vocabulary -> concept -> columns of the anatomy x phase S that it sums.
VOCABULARIES = {
    "anatomy": {structure: tuple(joint_column(structure, phase) for phase in PHASES) for structure in STRUCTURES},
    "phase": {phase: tuple(joint_column(structure, phase) for structure in STRUCTURES) for phase in PHASES},
    "anatomy_phase": {f"{structure}_{phase}": (joint_column(structure, phase),) for phase in PHASES for structure in STRUCTURES},
}
CONCEPT_NAMES = ("background", *VOCABULARIES["anatomy_phase"])


def concept_names(vocabulary):
    """Column index -> name of the profiles of ``vocabulary``, background first."""
    return dict(enumerate(("background", *VOCABULARIES[vocabulary])))


def vocabulary_profiles(S, vocabulary):
    """Concept profiles of ``vocabulary``: background column, then each concept's summed S columns (float32)."""
    concepts = VOCABULARIES[vocabulary]
    profiles = np.zeros((S.shape[0], 1 + len(concepts)), dtype=np.float32)
    profiles[:, 0] = S[:, 0]
    for index, columns in enumerate(concepts.values(), start=1):
        total = S[:, columns[0]]
        for column in columns[1:]:
            total = total + S[:, column]
        profiles[:, index] = total
    return profiles


def phase_encode(segments):
    """Map ES labels 1-3 to 4-6 so that each pixel label names an anatomy x phase concept.

    ``segments`` is ``N x 2 x H x W`` with ED in channel 0 and ES in channel 1.
    """
    encoded = segments.clone().long()
    encoded[:, 1] = torch.where(encoded[:, 1] > 0, encoded[:, 1] + 3, encoded[:, 1])
    return encoded


def activation_thresholds(activations, alpha):
    """tau_i: the (1 - alpha) quantile of neuron i's activations over all inputs and positions (Definition 2)."""
    n, k = activations.shape[:2]
    return np.percentile(activations.numpy().reshape(n, k, -1), (1 - alpha) * 100, axis=(0, 2))


def concept_profiles(activations, segments, thresholds, n_concepts=len(CONCEPT_NAMES)):
    """S (Eq. 2): IoU between activation masks B_i and concept masks M_j, aggregated over inputs.

    Activation maps are resized bilinearly to the mask grid and thresholded at
    ``A >= tau_i``; ``segments`` are phase-encoded labels. Returns float32 ``K x n_concepts``.
    """
    n_neurons = activations.shape[1]
    labels = segments.numpy().astype(np.int64, copy=False)
    concept_area = np.bincount(labels.reshape(-1), minlength=n_concepts)[:n_concepts].astype(np.float64)
    concept_area[0] = 0.0
    S = np.zeros((n_neurons, n_concepts), dtype=np.float32)
    for i in range(n_neurons):
        resized = torch.nn.functional.interpolate(activations[:, i:i + 1], size=labels.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
        active = resized.numpy() >= thresholds[i]
        t, y, x = np.nonzero(active)
        if t.size == 0:
            continue
        intersection = np.bincount(labels[t, :, y, x].reshape(-1), minlength=n_concepts)[:n_concepts].astype(np.float64)
        intersection[0] = 0.0
        union = float(active.sum()) + concept_area - intersection
        S[i] = np.divide(intersection, union, out=np.zeros(n_concepts, dtype=np.float64), where=union > 0)
    return S


def labelled_neurons(S, eta):
    """Neurons with an identified concept association, max_j S_ij >= eta (the set I)."""
    return S.max(axis=1) >= eta


def dominant_concept_counts(S, labelled, names):
    """Number of labelled neurons per dominant concept d_i = argmax_j S_ij, keyed by name."""
    counts = Counter(S[labelled].argmax(axis=1).tolist())
    return {names[int(concept)]: int(count) for concept, count in sorted(counts.items())}


def dominant_concept_json(S, labelled, names):
    return json.dumps(dominant_concept_counts(S, labelled, names))
