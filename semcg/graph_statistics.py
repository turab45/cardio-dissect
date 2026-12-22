"""Supplementary statistics of the SemCG partition (reported in the output tables, not in the paper body)."""

from itertools import combinations
from typing import NamedTuple

import networkx as nx
import numpy as np
from networkx.algorithms import community as nx_comm
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_mutual_info_score as ami_score

from .coactivation import labelled_submatrix, semantic_similarity
from .graph import threshold_coactivation
from .permutation import finite_permutation_test, permutation_p, permutation_z


def density_threshold(R, density):
    """theta* at which the graph keeps the strongest ``density`` fraction of neuron pairs."""
    pairs = np.triu_indices(R.shape[0], 1)
    return float(np.quantile(R[pairs], 1 - density))


def edge_reliability(R_train, R_eval, labelled):
    """Spearman correlation of labelled-pair coactivations between the training and evaluation cohorts."""
    train, evaluation = labelled_submatrix(R_train, labelled), labelled_submatrix(R_eval, labelled)
    pairs = np.triu_indices(len(train), 1)
    return spearmanr(train[pairs], evaluation[pairs])[0]


def partition_statistics(semcg, R, S, n_perm, seed):
    """Semantic coherence of the Louvain partition of ``semcg`` against label-permutation nulls.

    Hard labels (dominant concepts): mean cluster purity, AMI with the partition and
    attribute assortativity. Soft profiles: mean Q within minus between clusters
    (``soft_delta``). Thresholded alignment: Spearman of the graph weights with Q
    (``alignment_tau``). The three nulls draw from one generator, in this order.
    """
    rng = np.random.default_rng(seed)
    G, nodes, labels, clusters = semcg.graph, semcg.labelled_nodes, semcg.labels, semcg.cluster_labels
    labelled_graph = G.subgraph(nodes).copy()
    results = {"n_nodes": G.number_of_nodes(), "n_edges": G.number_of_edges(), "n_isolates": semcg.n_isolates, "n_comm": len(semcg.clusters), "modularity": nx_comm.modularity(G, semcg.clusters, weight="weight")}

    def hard_metrics(current_labels):
        purities = []
        for cluster in np.unique(clusters):
            members = clusters == cluster
            _, counts = np.unique(current_labels[members], return_counts=True)
            purities.append(counts.max() / members.sum())
        nx.set_node_attributes(labelled_graph, dict(zip(nodes, current_labels.tolist())), "concept")
        return float(np.mean(purities)), ami_score(current_labels, clusters), nx.attribute_assortativity_coefficient(labelled_graph, "concept")

    observed = hard_metrics(labels)
    null = np.array([hard_metrics(rng.permutation(labels)) for _ in range(n_perm)], dtype=np.float64)
    for name, value, null_values in zip(("purity", "ami", "assort"), observed, null.T):
        results[name] = float(value)
        results[f"{name}_z"], results[f"{name}_p"] = finite_permutation_test(value, null_values)

    Q = semantic_similarity(S[np.array(nodes)])
    pairs = np.triu_indices(len(nodes), 1)

    def soft_delta(cluster_labels):
        same = cluster_labels[pairs[0]] == cluster_labels[pairs[1]]
        return Q[pairs][same].mean() - Q[pairs][~same].mean()

    delta = soft_delta(clusters)
    null_delta = np.array([soft_delta(rng.permutation(clusters)) for _ in range(n_perm)])
    results.update(soft_delta=float(delta), soft_z=permutation_z(delta, null_delta), soft_p=permutation_p(delta, null_delta))

    weights = threshold_coactivation(R, semcg.theta)[np.ix_(nodes, nodes)]
    r = spearmanr(weights[pairs], Q[pairs])[0]
    null_r = np.nan_to_num(np.array([spearmanr(weights[pairs], Q[np.ix_(perm, perm)][pairs])[0] for perm in (rng.permutation(len(nodes)) for _ in range(n_perm))]))
    results.update(alignment_tau_r=float(r), alignment_tau_z=permutation_z(r, null_r), alignment_tau_p=permutation_p(r, null_r))
    return results


class SeedStability(NamedTuple):
    """Louvain partitions over seeds 0..n-1: AMI with the dominant concepts and pairwise self-agreement."""

    ami_mean: float
    ami_sd: float
    partition_stability: float
    ami_z: list


def seed_stability(semcg, n_seeds, n_perm, seed):
    """Re-run Louvain with seeds ``0..n_seeds-1`` on the SemCG graph.

    ``ami_z`` scores each seed's AMI against ``n_perm`` permutations of its partition.
    """
    rng = np.random.default_rng(seed)
    partitions, amis, z_scores = [], [], []
    for louvain_seed in range(n_seeds):
        node_to_cluster = {node: index for index, cluster in enumerate(nx_comm.louvain_communities(semcg.graph, weight="weight", seed=louvain_seed)) for node in cluster}
        partition = np.array([node_to_cluster[node] for node in semcg.labelled_nodes])
        ami = ami_score(semcg.labels, partition)
        null = np.array([ami_score(semcg.labels, rng.permutation(partition)) for _ in range(n_perm)])
        partitions.append(partition)
        amis.append(ami)
        z_scores.append(permutation_z(ami, null))
    pairwise = [ami_score(partitions[i], partitions[j]) for i, j in combinations(range(n_seeds), 2)]
    return SeedStability(float(np.mean(amis)), float(np.std(amis)), float(np.mean(pairwise)), z_scores)


def area_profiles(segments, n_concepts):
    """Per-input share of pixels of each phase-encoded concept (column 0 left at zero), float32."""
    labels = segments.numpy()
    profiles = np.zeros((labels.shape[0], n_concepts), dtype=np.float32)
    for concept in range(1, n_concepts):
        profiles[:, concept] = (labels == concept).mean(axis=(1, 2, 3))
    return profiles


def area_coupling(R, S, labelled, profiles, n_perm, threshold, seed):
    """Do strongly (anti-)correlated labelled pairs prefer concepts with similar area profiles?

    For pairs with R_ij >= threshold ("positive") and R_ij <= -threshold ("anti"),
    compares the mean cosine between the area profiles of their dominant concepts with
    a dominant-concept permutation null. Pair sets with fewer than 10 pairs are skipped
    without drawing from the generator. Returns ``{name: (n_pairs, observed, z, p)}``.
    """
    concepts = S[labelled].argmax(axis=1)
    pairs = np.triu_indices(len(concepts), 1)
    weights = labelled_submatrix(R, labelled)[pairs]
    profiles = profiles.astype(np.float32)
    similarity = [[float((profiles[:, a] @ profiles[:, b]) / (np.linalg.norm(profiles[:, a]) * np.linalg.norm(profiles[:, b]) + 1e-12)) for b in range(profiles.shape[1])] for a in range(profiles.shape[1])]
    rng = np.random.default_rng(seed)
    results = {}
    for name, selected in (("positive", weights >= threshold), ("anti", weights <= -threshold)):
        pair_list = list(zip(pairs[0][selected], pairs[1][selected]))
        if len(pair_list) < 10:
            continue

        def mean_similarity(current):
            return np.mean([similarity[int(current[a])][int(current[b])] for a, b in pair_list])

        observed = mean_similarity(concepts)
        null = np.array([mean_similarity(concepts[rng.permutation(len(concepts))]) for _ in range(n_perm)])
        results[name] = (len(pair_list), float(observed), float(permutation_z(observed, null)), float(permutation_p(observed, null, greater=name == "positive")))
    return results
