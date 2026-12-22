"""Segmentation ceiling for C4: concepts derived from the masks a segmentation network predicts.

Uses the public CineMA short-axis segmentation checkpoints (fine-tuned on the same dataset's training split).
"""

import numpy as np
import pandas as pd
import torch
from monai.transforms import Compose, ScaleIntensityd, SpatialPadd

from semcg.data import PHASES, central_slice_index, load_datasets, read_volume

from .concept_bank import CONCEPTS, IS_LABEL, ConceptBank, group_of
from .native import pack

CHECKPOINTS = {"acdc": "acdc_sax", "mnms2_sax": "mnms2_sax"}


def predicted_segments(cfg, cohort, seed=0):
    """Central-slice label maps N x 2 x H x W of the report cohort, predicted from the whole short-axis stack."""
    from cinema import ConvUNetR

    name = CHECKPOINTS[cfg.dataset]
    model = ConvUNetR.from_finetuned(repo_id="mathpluscode/CineMA", model_filename=f"finetuned/segmentation/{name}/{name}_{seed}.safetensors", config_filename=f"finetuned/segmentation/{name}/config.yaml").eval()
    transform = Compose([ScaleIntensityd(keys="sax"), SpatialPadd(keys="sax", spatial_size=(192, 192, 16), method="end")])
    _, val, test = load_datasets(cfg.semcg)
    sources = {str(pid): (part, int(slices)) for part in (val, test) for pid, slices in zip(part.metadata["pid"], part.metadata["n_slices"])}
    out = np.zeros((len(cohort), 2, *cohort.valid.shape[1:]), dtype=np.int16)
    for i, pid in enumerate(cohort.pids):
        part, n_slices = sources[pid]
        volumes = [read_volume(part.image_path(pid, phase)).astype(np.float32) for phase in PHASES]
        middle = central_slice_index(min(n_slices, *(volume.shape[-1] for volume in volumes)))
        first = max(0, min(middle - 8, volumes[0].shape[-1] - 16))  # the network takes at most 16 slices
        for p, volume in enumerate(volumes):
            batch = transform({"sax": torch.from_numpy(volume[None, ..., first : first + 16])})["sax"]
            with torch.no_grad():
                logits = model({"sax": torch.as_tensor(np.asarray(batch))[None].float()})["sax"]
            out[i, p] = logits.argmax(1)[0, ..., middle - first].numpy()
    return out


def run_ceiling(ctx):
    """IoU and cIoU of every concept built from predicted instead of reference masks."""
    cohort = ctx.report_cohort
    segments = predicted_segments(ctx.cfg, cohort)
    bank = ConceptBank.from_segments(segments, cohort.valid, ctx.cfg)
    bits = pack(bank.masks.transpose(1, 0, 2, 3), np.full(len(CONCEPTS), 0.5))[None]
    test = ctx.report.area_test(bits, ctx.permutations)
    table = pd.DataFrame({"concept": CONCEPTS, "group": [group_of(name) for name in CONCEPTS], "ceiling_iou": test["score"][0], "ceiling_ciou": test["corrected"][0], "p": test["p"][0]})
    return table[IS_LABEL].reset_index(drop=True), segments
