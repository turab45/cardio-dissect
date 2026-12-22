"""Semantic composition of SemCG clusters (Section 4.3, Figure 2)."""

from collections import Counter

import pandas as pd
from scipy.stats import hypergeom
from statsmodels.stats.multitest import multipletests


def cluster_enrichment(semcg, min_labelled):
    """Dominant-concept counts per cluster with hypergeometric over-representation p-values.

    One row per (cluster ``comm``, dominant concept ``concept``) with ``k`` labelled
    neurons, for clusters with at least ``min_labelled`` labelled neurons. ``p_adj`` is
    Benjamini-Hochberg adjusted over all rows. Returns ``None`` when no cluster qualifies.
    """
    label_of = dict(zip(semcg.labelled_nodes, semcg.labels.tolist()))
    totals = Counter(label_of.values())
    rows = []
    for index, cluster in enumerate(semcg.clusters):
        members = [node for node in cluster if node in label_of]
        if len(members) < min_labelled:
            continue
        for concept, k in Counter(label_of[node] for node in members).items():
            rows.append({"comm": index, "concept": concept, "k": k, "p": hypergeom.sf(k - 1, len(label_of), totals[concept], len(members))})
    if not rows:
        return None
    enrichment = pd.DataFrame(rows)
    enrichment["p_adj"] = multipletests(enrichment["p"], method="fdr_bh")[1]
    return enrichment


def cluster_composition(enrichment):
    """Share of each cluster's labelled neurons per dominant concept (Figure 2): clusters x concepts."""
    counts = enrichment.pivot_table(index="comm", columns="concept", values="k", aggfunc="sum", fill_value=0)
    return counts.div(counts.sum(axis=1), axis=0)
