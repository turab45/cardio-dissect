"""Semantic Coactivation Graphs (SemCG) for cardiac MRI classifiers.

The package follows the four phases of the manuscript:

1. mapping     -- ``concepts`` (S, Eq. 2) and ``coactivation`` (R, Eq. 3)
2. alignment   -- ``coactivation.alignment`` (Q, Eq. 4; r_align, Definition 4)
3. clustering  -- ``graph`` (Definition 5, Louvain) and ``composition``
4. evaluation  -- ``ablation`` (Delta_KL, Eq. 7; flip rate)

``pipeline.run_model`` chains them for one classifier; ``reporting`` writes and
summarises the outputs. See ``config`` for the mapping between paper symbols and
code names.
"""
