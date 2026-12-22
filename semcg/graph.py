"""The semantic coactivation graph and its Louvain clusters (Definition 5, Section 3.3)."""

from dataclasses import dataclass
from functools import cached_property

import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms import community as nx_comm


@dataclass
class SemCG:
    """G = (V, E, w, S) after removing isolated neurons, with its Louvain partition.

    ``clusters`` are the Louvain communities (sets of neuron indices) sorted largest
    first; ties keep Louvain's order. ``labelled_nodes`` are the graph's labelled
    neurons in node order and ``labels`` their dominant concepts d_i.
    """

    graph: nx.Graph
    clusters: list
    labelled_nodes: list
    labels: np.ndarray
    theta: float
    n_isolates: int

    @cached_property
    def node_to_cluster(self):
        return {node: index for index, cluster in enumerate(self.clusters) for node in cluster}

    @cached_property
    def cluster_labels(self):
        """Cluster index of each labelled node, aligned with ``labels``."""
        return np.array([self.node_to_cluster[node] for node in self.labelled_nodes])

    def membership(self, concept_names):
        """One row per graph neuron: cluster, cluster size, labelled flag, dominant concept and max_j S_ij."""
        rows = []
        for node, attributes in self.graph.nodes(data=True):
            concept = attributes.get("concept")
            cluster = self.node_to_cluster[node]
            rows.append({
                "neuron": node,
                "cluster": cluster,
                "cluster_size": len(self.clusters[cluster]),
                "labelled": concept is not None,
                "dominant_concept": concept_names[concept] if concept is not None else "",
                "semantic_score": attributes["semantic_score"],
            })
        return pd.DataFrame(rows).sort_values(["cluster", "neuron"], kind="stable").reset_index(drop=True)


def threshold_coactivation(R, theta):
    """Edge weights of Definition 5: R_ij where R_ij >= theta, else 0."""
    return np.where(R >= theta, R, 0.0)


def coactivation_graph(R, S, labelled, theta):
    """Weighted graph with edges {i, j}, i < j, R_ij >= theta; isolated neurons removed.

    Nodes are added in neuron order and edges in row-major order: Louvain's result
    depends on this insertion order. Each node stores ``semantic_score`` = max_j S_ij
    and, if labelled, ``concept`` = argmax_j S_ij.
    """
    W = threshold_coactivation(R, theta)
    G = nx.Graph()
    for i in range(W.shape[0]):
        attributes = {"semantic_score": float(S[i].max())}
        if labelled[i]:
            attributes["concept"] = int(S[i].argmax())
        G.add_node(i, **attributes)
    for i, j in zip(*np.nonzero(W)):
        if i < j:
            G.add_edge(int(i), int(j), weight=float(W[i, j]))
    isolates = list(nx.isolates(G))
    G.remove_nodes_from(isolates)
    return G, len(isolates)


def louvain_clusters(G, seed):
    """Louvain communities of the weighted graph, sorted by size, largest first."""
    return sorted(nx_comm.louvain_communities(G, weight="weight", seed=seed), key=len, reverse=True)


def build_semcg(R, S, labelled, theta, seed):
    """SemCG of coactivation ``R`` annotated with concept profiles ``S`` (Definition 5)."""
    G, n_isolates = coactivation_graph(R, S, labelled, theta)
    labelled_nodes = [node for node in G.nodes if "concept" in G.nodes[node]]
    labels = np.array([G.nodes[node]["concept"] for node in labelled_nodes])
    return SemCG(graph=G, clusters=louvain_clusters(G, seed), labelled_nodes=labelled_nodes, labels=labels, theta=theta, n_isolates=n_isolates)
