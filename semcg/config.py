"""Every hyperparameter, seed and dataset definition used for the manuscript.

Paper notation -> code names
----------------------------
=====================  ===========================  ==========================================
Paper                  Code                         Meaning
=====================  ===========================  ==========================================
A_i(x_t)               ``activations[t, i]``        activation map of neuron (channel) i
a_i(x_t), Eq. 1        ``pooled_activations``       spatial average of A_i(x_t)
tau_i (Definition 2)   ``thresholds[i]``            per-neuron activation threshold; the
                                                    (1 - alpha) quantile of training activations
alpha                  ``SemCGConfig.alpha``        top-quantile fraction defining tau_i
S, Eq. 2               ``S`` (legacy name ``X``)    neuron x concept IoU matrix, float32
I = {i : s_i != 0}     ``labelled``                 implemented as max_j S_ij >= eta
eta                    ``SemCGConfig.eta``          labelling threshold on max_j S_ij
R, Eq. 3               ``R`` / ``R_train``/``R_eval``  Spearman coactivation, zero diagonal
Q, Eq. 4               ``Q``                        cosine similarity of labelled profiles
r_align, Definition 4  ``alignment(...).r``         Spearman(max(R, 0), Q) over i < j in I
theta (Definition 5)   ``SemCGConfig.theta``        edge threshold R_ij >= theta (legacy ``tau``)
G = (V, E, w, S)       ``SemCG``                    graph, Louvain clusters, dominant concepts
V_k                    ``SemCG.clusters[k]``        k-th Louvain cluster, largest first
d_i                    ``SemCG.labels``             dominant concept argmax_j S_ij, i in I
Delta_KL(V_k), Eq. 7   ``kl_divergence``            mean KL(p || p^(-V_k)) over inputs
flip rate              ``flip_rate``                share of inputs whose argmax changes
"Test" split           evaluation cohort            official validation + official test
=====================  ===========================  ==========================================

The code keeps a zero "background" column in S (column 0, never associated) so that
column j is the phase-encoded segmentation label j (see ``concepts``).
"""

import os
from dataclasses import dataclass
from pathlib import Path

import torch

DEFAULT_RESULTS_ROOT = "/media/kislay/New Volume/Turab/results/cinema_reproduction"
ACDC_CLASSES = ("DCM", "HCM", "MINF", "NOR", "RV")
MNMS2_CLASSES = ("ARR", "CIA", "FALL", "HCM", "LV", "NOR")
ARCHITECTURES = ("mobilenet_v3_small", "efficientnet_b0", "mobilenet_v3_large", "densenet121", "efficientnet_b3", "resnet18", "resnet34", "resnet50", "densenet161", "convnext_tiny")


@dataclass(frozen=True)
class DatasetSpec:
    """Where a dataset and its classifiers live and what the splits must contain.

    ``checkpoint_metadata`` lists the values every checkpoint must carry, in
    addition to backbone, formulation and initialisation.
    """

    name: str
    task: str
    view: str
    classes: tuple
    architectures: tuple
    split_sizes: dict
    checkpoint_metadata: dict
    val_patients_per_class: int | None = None


DATASETS = {
    "acdc": DatasetSpec(
        name="acdc",
        task="acdc_sax_mid_2d",
        view="sax",
        classes=ACDC_CLASSES,
        architectures=ARCHITECTURES,
        split_sizes={"train": 90, "val": 10, "test": 50, "eval": 60},
        checkpoint_metadata={"family": "acdc_2d_architecture_bank"},
        val_patients_per_class=2,
    ),
    "mnms2": DatasetSpec(
        name="mnms2",
        task="mnms2_lax_4c",
        view="lax_4c",
        classes=MNMS2_CLASSES,
        architectures=ARCHITECTURES + ("convnext_small",),
        split_sizes={"train": 160, "val": 30, "test": 110, "eval": 140},
        checkpoint_metadata={"family": "architecture_bank", "task": "mnms2_lax_4c", "dimensionality": 2, "classes": list(MNMS2_CLASSES)},
    ),
    # Central short-axis slice of M&Ms-2 (added for dissect/); ``name`` stays the CineMA dataset and data folder.
    "mnms2_sax": DatasetSpec(
        name="mnms2",
        task="mnms2_sax_mid_2d",
        view="sax",
        classes=MNMS2_CLASSES,
        architectures=ARCHITECTURES,
        split_sizes={"train": 160, "val": 30, "test": 110, "eval": 140},
        checkpoint_metadata={"family": "mnms2_sax_mid_2d_architecture_bank", "task": "mnms2_sax_mid_2d", "dimensionality": 2, "classes": list(MNMS2_CLASSES)},
    ),
}


@dataclass
class SemCGConfig:
    """Hyperparameters and seeds of one SemCG run (defaults reproduce the manuscript)."""

    dataset: str = "mnms2"

    # Mapping and graph (Sections 3.1-3.3)
    alpha: float = 0.005
    eta: float = 0.015
    theta: float = 0.35
    min_labelled_neurons: int = 10

    # Supplementary graph statistics
    graph_density: float = 0.02
    area_threshold: float = 0.35
    min_labelled_per_cluster: int = 3

    # Permutation and repetition counts
    n_alignment_permutations: int = 1000
    n_graph_permutations: int = 500
    n_area_permutations: int = 1000
    n_louvain_seeds: int = 10
    n_stability_permutations: int = 200
    n_random_groups: int = 1000

    # Cluster ablation (Section 3.3): the first ``max_ablated_clusters`` clusters of size >= ``min_cluster_size``
    do_ablation: bool = True
    max_ablated_clusters: int = 8
    min_cluster_size: int = 3

    # Seeds
    graph_seed: int = 42
    alignment_seed: int = 7
    area_seed: int = 3
    stability_seed: int = 0
    ablation_seed: int = 2
    split_seed: int = 0

    # Data loading and checkpoints
    batch_size: int = 16
    num_workers: int = 0
    model_seed: int = 0
    formulation: str = "stacked"
    initialization: str = "imagenet"
    output_root: Path = Path("semcg_outputs")

    def __post_init__(self):
        self.dataset = self.dataset.lower()
        if self.dataset not in DATASETS:
            raise ValueError(f"Unknown dataset {self.dataset!r}. Choose one of {sorted(DATASETS)}.")
        self.output_root = Path(self.output_root)

    @property
    def spec(self):
        return DATASETS[self.dataset]

    @property
    def results_root(self):
        return Path(os.environ.get("CINEMA_RESULTS_ROOT", DEFAULT_RESULTS_ROOT)).expanduser().resolve()

    @property
    def data_root(self):
        return self.results_root / "processed" / self.spec.name

    @property
    def model_root(self):
        return self.results_root / "architecture_bank" / "2d" / self.spec.task

    @property
    def output_dir(self):
        return self.output_root / self.dataset

    @property
    def device(self):
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
