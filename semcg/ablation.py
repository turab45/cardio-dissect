"""Functional importance of SemCG clusters by ablation (Section 3.3, Eq. 7; Table 2, Figure 3)."""

from collections import Counter
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch
from torch.utils.data import SequentialSampler


@contextmanager
def zero_channels(layer, channels):
    """Set the activation maps of ``channels`` to zero in every forward pass of ``layer``.

    An empty selection leaves the layer untouched.
    """
    channels = list(channels)
    if not channels:
        yield
        return

    def hook(module, inputs, output):
        mask = torch.zeros(output.shape[1], dtype=torch.bool, device=output.device)
        mask[channels] = True
        output = output.clone()
        output[:, mask] = 0
        return output

    handle = layer.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def predict_probabilities(model, loader, device, layer=None, ablate=()):
    """Softmax class probabilities of every input, optionally with ``ablate`` channels of ``layer`` zeroed.

    The loader must be sequential so that clean and ablated predictions pair the same inputs.
    """
    if not isinstance(loader.sampler, SequentialSampler):
        raise ValueError("Ablation requires a sequential loader to pair identical inputs.")
    probabilities = []
    with zero_channels(layer, ablate), torch.no_grad():
        for batch in loader:
            probabilities.append(torch.softmax(model(batch[0].to(device)), dim=1).cpu())
    return torch.cat(probabilities)


def kl_divergence(p, q):
    """KL(p || q) per input (the summand of Eq. 7), with 1e-8 added to both distributions."""
    return (p * torch.log((p + 1e-8) / (q + 1e-8))).sum(dim=1).numpy()


def flip_rate(p, q):
    """Share of inputs whose predicted class differs between p and q."""
    return float((p.argmax(1) != q.argmax(1)).float().mean())


def burden_specificity(delta, random_delta, segments, dominant):
    """Ablation effect on inputs with above- vs below-median area of the cluster's dominant concept.

    Returns ``None`` when either group has fewer than three inputs.
    """
    burden = (segments == dominant).float().mean(dim=(1, 2, 3)).numpy()
    high = burden > np.median(burden)
    if high.sum() < 3 or (~high).sum() < 3:
        return None
    row = {"dom_concept": dominant, "n_high": int(high.sum()), "n_low": int((~high).sum()), "kl_high": float(delta[high].mean()), "kl_low": float(delta[~high].mean()), "rnd_high": float(random_delta[:, high].mean()), "rnd_low": float(random_delta[:, ~high].mean())}
    row["specificity"] = row["kl_high"] - row["kl_low"]
    row["spec_ratio"] = row["kl_high"] / (row["kl_low"] + 1e-9)
    return row


def tested_clusters(clusters, max_clusters, min_size):
    """(index, cluster) of the first ``max_clusters`` clusters that have at least ``min_size`` neurons."""
    return [(index, cluster) for index, cluster in enumerate(clusters) if len(cluster) >= min_size and index < max_clusters]


def cluster_ablation(model, layer, loader, clusters, n_neurons, device, segments, node_to_label, n_random, seed, max_clusters, min_size):
    """Delta_KL (Eq. 7) and flip rate of each tested cluster, against size-matched random groups.

    For each tested cluster V_k, ``n_random`` groups of |V_k| distinct neurons are drawn
    from all ``n_neurons`` neurons of the layer. ``rnd``/``rnd_sd`` summarise their KL
    over groups and inputs. When the cluster has labelled neurons, the burden
    specificity of its most common dominant concept is added (see ``burden_specificity``).
    """
    rng = np.random.default_rng(seed)
    clean = predict_probabilities(model, loader, device)
    rows = []
    for index, cluster in tested_clusters(clusters, max_clusters, min_size):
        ablated = predict_probabilities(model, loader, device, layer, cluster)
        delta = kl_divergence(clean, ablated)
        random_delta = np.stack([kl_divergence(clean, predict_probabilities(model, loader, device, layer, rng.choice(n_neurons, len(cluster), replace=False))) for _ in range(n_random)])
        row = {"comm": index, "size": len(cluster), "kl": float(delta.mean()), "rnd": float(random_delta.mean()), "rnd_sd": float(random_delta.std()), "flip": flip_rate(clean, ablated)}
        labels = [node_to_label[node] for node in cluster if node in node_to_label]
        if labels:
            row.update(burden_specificity(delta, random_delta, segments, int(Counter(labels).most_common(1)[0][0])) or {})
        rows.append(row)
        print(f"  cluster {index:02d}: KL={row['kl']:.4f} (random {row['rnd']:.4f}±{row['rnd_sd']:.4f}), flip={row['flip']:.3f}")
    return pd.DataFrame(rows)
