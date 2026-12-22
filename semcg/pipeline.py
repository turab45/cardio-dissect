"""SemCG analysis of one classifier layer: mapping, alignment, clustering and evaluation phases."""

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .ablation import cluster_ablation
from .activations import extract_activations
from .coactivation import Alignment, alignment, coactivation_matrix, labelled_submatrix, semantic_similarity
from .composition import cluster_enrichment
from .concepts import CONCEPT_NAMES, VOCABULARIES, activation_thresholds, concept_profiles, dominant_concept_counts, labelled_neurons, phase_encode, vocabulary_profiles
from .graph import SemCG, build_semcg
from .graph_statistics import SeedStability, area_coupling, area_profiles, density_threshold, edge_reliability, partition_statistics, seed_stability
from .models import feature_layer, load_classifier

# The vocabulary whose SemCG is clustered, enriched and ablated (Sections 4.3-4.4).
MAIN_VOCABULARY = "anatomy_phase"


@dataclass
class VocabularyAnalysis:
    """Alignment and graph statistics of one concept vocabulary on the same labelled neurons."""

    name: str
    profiles: np.ndarray
    Q: np.ndarray
    alignment_train: Alignment
    alignment_eval: Alignment
    semcg: SemCG
    statistics: dict
    density_statistics: dict


@dataclass
class SemCGResult:
    """Everything derived from the activations of one layer of one classifier.

    ``S`` has the anatomy x phase columns of ``concepts.CONCEPT_NAMES``; ``Q``,
    ``semcg`` and the alignments of the main vocabulary are exposed as properties.
    """

    tag: str
    layer: str
    n_train: int
    n_eval: int
    thresholds: np.ndarray
    S: np.ndarray
    labelled: np.ndarray
    R_train: np.ndarray
    R_eval: np.ndarray
    theta_density: float
    vocabularies: dict
    edge_reliability: float
    stability: SeedStability
    area: dict
    enrichment: pd.DataFrame | None
    ablation: pd.DataFrame | None
    minutes: float = field(default=np.nan)

    @property
    def main(self):
        return self.vocabularies[MAIN_VOCABULARY]

    @property
    def Q(self):
        return self.main.Q

    @property
    def semcg(self):
        return self.main.semcg

    @property
    def clusters(self):
        return self.main.semcg.clusters


def concept_mapping(train_activations, train_segments, cfg):
    """tau_i, S (Eq. 2) and the labelled neurons I from the training cohort."""
    thresholds = activation_thresholds(train_activations, cfg.alpha)
    S = concept_profiles(train_activations, train_segments, thresholds)
    labelled = labelled_neurons(S, cfg.eta)
    counts = dominant_concept_counts(S, labelled, dict(enumerate(CONCEPT_NAMES)))
    print(f"  labelled neurons: {labelled.sum()}/{len(labelled)}; dominant concepts: {counts}")
    if labelled.sum() < cfg.min_labelled_neurons or len(counts) < 2:
        raise RuntimeError(f"Semantic eligibility failed: {labelled.sum()} labelled neurons, {len(counts)} concepts.")
    return thresholds, S, labelled


def analyse_vocabulary(name, S, labelled, R_train, R_eval, theta_density, cfg):
    """Alignment (Definition 4) and SemCG statistics at theta and at the density-matched theta*."""
    profiles = vocabulary_profiles(S, name)
    Q = semantic_similarity(profiles[labelled])
    alignment_train = alignment(labelled_submatrix(R_train, labelled), Q, cfg.n_alignment_permutations, cfg.alignment_seed)
    alignment_eval = alignment(labelled_submatrix(R_eval, labelled), Q, cfg.n_alignment_permutations, cfg.alignment_seed)
    print(f"  [{name}] r_align train={alignment_train.r:.4f}, eval={alignment_eval.r:.4f}")
    semcg = build_semcg(R_eval, profiles, labelled, cfg.theta, cfg.graph_seed)
    statistics = partition_statistics(semcg, R_eval, profiles, cfg.n_graph_permutations, cfg.graph_seed)
    density_semcg = build_semcg(R_eval, profiles, labelled, theta_density, cfg.graph_seed)
    density_statistics = partition_statistics(density_semcg, R_eval, profiles, cfg.n_graph_permutations, cfg.graph_seed)
    return VocabularyAnalysis(name, profiles, Q, alignment_train, alignment_eval, semcg, statistics, density_statistics)


def analyse_layer(tag, model, train_loader, eval_loader, cfg, layer=None):
    """Run the four SemCG phases on ``layer`` of ``model`` (default: its last feature layer).

    S and R_train come from the training cohort; R_eval, the SemCG and the ablations
    from the evaluation cohort.
    """
    layer_name, layer = feature_layer(model, layer)
    train_activations, train_segments = extract_activations(model, train_loader, layer, cfg.device)
    eval_activations, eval_segments = extract_activations(model, eval_loader, layer, cfg.device)
    if train_segments is None or eval_segments is None:
        raise RuntimeError("SemCG requires segmentation masks for both cohorts.")
    train_segments, eval_segments = phase_encode(train_segments), phase_encode(eval_segments)
    print(f"[{tag}] {layer_name}: train activations={tuple(train_activations.shape)}, eval activations={tuple(eval_activations.shape)}")

    # Mapping phase
    thresholds, S, labelled = concept_mapping(train_activations, train_segments, cfg)
    R_train, R_eval = coactivation_matrix(train_activations), coactivation_matrix(eval_activations)

    # Alignment and clustering phases, for every vocabulary on the same graph
    theta_density = density_threshold(R_eval, cfg.graph_density)
    vocabularies = {name: analyse_vocabulary(name, S, labelled, R_train, R_eval, theta_density, cfg) for name in VOCABULARIES}
    main = vocabularies[MAIN_VOCABULARY].semcg
    enrichment = cluster_enrichment(main, cfg.min_labelled_per_cluster)

    # Evaluation phase
    ablation = None
    if cfg.do_ablation:
        node_to_label = dict(zip(main.labelled_nodes, main.labels.tolist()))
        ablation = cluster_ablation(model, layer, eval_loader, main.clusters, S.shape[0], cfg.device, eval_segments, node_to_label, cfg.n_random_groups, cfg.ablation_seed, cfg.max_ablated_clusters, cfg.min_cluster_size)

    return SemCGResult(
        tag=tag,
        layer=layer_name,
        n_train=train_activations.shape[0],
        n_eval=eval_activations.shape[0],
        thresholds=thresholds,
        S=S,
        labelled=labelled,
        R_train=R_train,
        R_eval=R_eval,
        theta_density=theta_density,
        vocabularies=vocabularies,
        edge_reliability=edge_reliability(R_train, R_eval, labelled),
        stability=seed_stability(main, cfg.n_louvain_seeds, cfg.n_stability_permutations, cfg.stability_seed),
        area=area_coupling(R_eval, S, labelled, area_profiles(train_segments, len(CONCEPT_NAMES)), cfg.n_area_permutations, cfg.area_threshold, cfg.area_seed),
        enrichment=enrichment,
        ablation=ablation,
    )


def run_model(tag, train_loader, eval_loader, cfg, layer=None):
    """Load classifier ``tag`` of ``cfg.dataset`` and analyse ``layer`` (default: its last feature layer)."""
    start = time.perf_counter()
    result = analyse_layer(tag, load_classifier(tag, cfg), train_loader, eval_loader, cfg, layer)
    result.minutes = round((time.perf_counter() - start) / 60, 1)
    return result
