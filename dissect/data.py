"""Fit (train) and report (SemCG evaluation) cohorts as in-memory tensors."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from semcg.data import evaluation_cohort, load_datasets, sequential_loader

from .concept_bank import ConceptBank


@dataclass
class Cohort:
    images: torch.Tensor  # N x 2 x H x W float32
    segments: torch.Tensor  # N x 2 x H x W int16
    valid: np.ndarray  # N x H x W bool, False in padding
    labels: np.ndarray  # N, index into classes
    strata: np.ndarray  # N, permutation strata (0 for ACDC, vendor for M&Ms-2)
    vendors: list
    pids: list
    classes: tuple
    bank: ConceptBank

    def __len__(self):
        return len(self.pids)


def _vendor_table(semcg_cfg):
    frames = [pd.read_csv(path, dtype={"pid": str}) for path in sorted(semcg_cfg.data_root.glob("*_metadata.csv"))]
    table = pd.concat(frames)
    return dict(zip(table["pid"], table["vendor"])) if "vendor" in table else {}


def _collect(dataset, cfg, vendors):
    images, segments, valid, labels, pids = [], [], [], [], []
    for index in range(len(dataset)):
        image, segment, meta = dataset[index]
        inside = np.zeros(image.shape[-2:], dtype=bool)
        inside[: meta["orig_shape"][0], : meta["orig_shape"][1]] = True
        images.append(torch.as_tensor(np.asarray(image), dtype=torch.float32))
        segments.append(segment.to(torch.int16))
        valid.append(inside)
        labels.append(cfg.semcg.spec.classes.index(meta["pathology"]))
        pids.append(str(meta["pid"]))
    names = [vendors.get(pid, "single") for pid in pids]
    strata = np.unique(names, return_inverse=True)[1]
    segments, valid = torch.stack(segments), np.stack(valid)
    return Cohort(torch.stack(images), segments, valid, np.array(labels), strata, names, pids, cfg.semcg.spec.classes, ConceptBank.from_segments(segments.numpy(), valid, cfg))


def load_cohorts(cfg):
    """``(fit, report)`` cohorts: official training patients, and validation + test patients."""
    semcg_cfg = cfg.semcg
    train, val, test = load_datasets(semcg_cfg)
    vendors = _vendor_table(semcg_cfg)
    return _collect(train, cfg, vendors), _collect(evaluation_cohort(val, test, train, semcg_cfg), cfg, vendors)


def tensor_loader(cohort, batch_size=32):
    """Sequential ``(image, segments)`` batches for SemCG's functions."""
    return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(cohort.images, cohort.segments), batch_size=batch_size, shuffle=False)


__all__ = ["Cohort", "load_cohorts", "sequential_loader", "tensor_loader"]
