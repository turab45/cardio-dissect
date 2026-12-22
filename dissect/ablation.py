"""Causal role of concept detectors (C5): mean-ablate them and measure the loss per diagnosis."""

from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .calibration import holm
from .concept_bank import GROUPS, group_of
from .config import EXPECTED_LINKS
from .layers import tail


@contextmanager
def mean_channels(layer, channels, mean_maps):
    """Replace the given channels with their mean activation map (``mean_maps`` is K x h x w)."""
    index = torch.as_tensor(list(channels), dtype=torch.long)

    def hook(module, inputs, output):
        if not len(index):
            return output
        output = output.clone()
        output[:, index] = mean_maps[index].to(output.device, output.dtype)
        return output

    handle = layer.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def pooled_head(model, name):
    """Split the network after its last stage into a channel-wise part that ends in global pooling, and the rest.

    Replacing channels before pooling then equals replacing entries of the pooled vector, so thousands of random
    sets cost one matrix product. Only valid for a layer with no further convolution.
    """
    modules = list(tail(model, name))
    pool = next(i for i, module in enumerate(modules) if isinstance(module, nn.AdaptiveAvgPool2d))
    if any(not isinstance(module, nn.ReLU) for module in modules[:pool]):
        raise ValueError(f"{name} is not the last stage")
    head = nn.Sequential(*modules[pool + 1 :])
    return (lambda maps: nn.Sequential(*modules[:pool])(maps.clone()).mean((2, 3))), (lambda pooled: head(pooled[:, :, None, None]))


def set_effects(pooled, replacement, head, sets, labels, n_classes, clean, batch=200_000_000):
    """Drop in per-class recall and in the true-class logit for each unit set (S x K bool): two S x Y arrays."""
    n, k = pooled.shape
    recall, logit = [], []
    onehot = torch.nn.functional.one_hot(labels, n_classes).float()
    size = onehot.sum(0)
    correct = (clean.argmax(1) == labels).float()
    true = clean.gather(1, labels[:, None])[:, 0]
    for block in sets.split(max(1, batch // (n * k))):
        mask = block[:, None].float()
        out = head((pooled * (1 - mask) + replacement * mask).reshape(-1, k)).reshape(len(block), n, -1)
        recall.append(((correct - (out.argmax(-1) == labels).float()) @ onehot) / size)
        logit.append(((true - out.gather(2, labels.expand(len(block), n)[..., None])[..., 0]) @ onehot) / size)
    return torch.cat(recall).numpy(), torch.cat(logit).numpy()


def ablate_layer(ctx, model, name, fit_maps, report_maps, labels, categories):
    """Ablate the calibrated detectors of every concept and concept group of the last stage.

    ``labels``/``categories`` describe each unit. Random sets of equal size come from all units of the layer.
    ``p_holm`` corrects over all rows of one level (concept or group); ``p_holm_expected`` only over the
    pre-specified group-class links of H7.
    """
    cfg, cohort = ctx.cfg, ctx.report_cohort
    with torch.no_grad():
        pool, head = pooled_head(model, name)
        pooled, replacement = pool(report_maps), pool(fit_maps.mean(0, keepdim=True))[0]
        zero = torch.zeros_like(replacement)
        truth, classes = torch.as_tensor(cohort.labels), cohort.classes
        clean = head(pooled)
        detector = categories == "concept"
        groups = np.array([group_of(label) if label else "" for label in labels])
        sets = [("concept", concept, np.nonzero(detector & (labels == concept))[0]) for concept in sorted(set(labels[detector]))]
        sets += [("group", group, np.nonzero(detector & (groups == group))[0]) for group in GROUPS]
        sets += [("category", category, np.nonzero(categories == category)[0]) for category in ("concept", "location", "unaligned")]
        sets = [row for row in sets if len(row[2]) >= cfg.min_group_units]
        rng = np.random.default_rng(cfg.ablation_seed)
        k, rows, random = pooled.shape[1], [], {}
        for level, concept, members in sets:
            size = len(members)
            if size not in random:
                scores = torch.from_numpy(rng.random((cfg.n_random_sets, k), dtype=np.float32))
                chosen = torch.zeros(cfg.n_random_sets, k, dtype=torch.bool).scatter_(1, scores.topk(size, dim=1).indices, True) if size < k else torch.ones(1, k, dtype=torch.bool)
                random[size] = set_effects(pooled, replacement, head, chosen, truth, len(classes), clean)
            mask = torch.zeros(1, k, dtype=torch.bool)
            mask[0, members] = True
            recall, logit = set_effects(pooled, replacement, head, mask, truth, len(classes), clean)
            recall_zero, logit_zero = set_effects(pooled, zero, head, mask, truth, len(classes), clean)
            for y, diagnosis in enumerate(classes):
                null_recall, null_logit = random[size][0][:, y], random[size][1][:, y]
                rows.append({"level": level, "concept": concept, "n_units": size, "class": diagnosis, "expected": level == "group" and diagnosis in EXPECTED_LINKS[cfg.dataset].get(concept, ()), "recall_drop": recall[0, y], "random_recall_drop": null_recall.mean(), "p_recall": (1 + (null_recall >= recall[0, y] - 1e-6).sum()) / (1 + len(null_recall)), "logit_drop": logit[0, y], "random_logit_drop": null_logit.mean(), "random_logit_sd": null_logit.std(), "p_logit": (1 + (null_logit >= logit[0, y] - 1e-6).sum()) / (1 + len(null_logit)), "zero_recall_drop": recall_zero[0, y], "zero_logit_drop": logit_zero[0, y]})
    out = pd.DataFrame(rows)
    if len(out):
        out["z_logit"] = (out["logit_drop"] - out["random_logit_drop"]) / out["random_logit_sd"].clip(lower=1e-9)
        for measure in ("recall", "logit"):
            out[f"p_holm_{measure}"] = out.groupby("level")[f"p_{measure}"].transform(holm)
            expected = out["expected"]
            out[f"p_holm_expected_{measure}"] = np.nan
            if expected.any():
                out.loc[expected, f"p_holm_expected_{measure}"] = holm(out.loc[expected, f"p_{measure}"])
    return out


def unit_importance(ctx, model, name, fit_maps, report_maps):
    """Mean drop of each class's true logit when one unit is mean-ablated: K x Y."""
    with torch.no_grad():
        pool, head = pooled_head(model, name)
        pooled, replacement = pool(report_maps), pool(fit_maps.mean(0, keepdim=True))[0]
        truth = torch.as_tensor(ctx.report_cohort.labels)
        return set_effects(pooled, replacement, head, torch.eye(pooled.shape[1], dtype=torch.bool), truth, len(ctx.report_cohort.classes), head(pooled))[1]
