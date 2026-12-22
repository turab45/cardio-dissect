"""ACDC and M&Ms-2 patients with their ED/ES images and segmentation masks.

Every sample is ``(image, segments, metadata)``: a 2 x H x W ED/ES image stack, the
matching 2 x H x W anatomy labels (0 background, 1 RV, 2 MYO, 3 LV) zero-padded to
the image grid, and the patient id and pathology. Images use the deterministic
evaluation transform of the classifiers' training code.
"""

import importlib
import inspect
import os
from pathlib import Path

os.environ.setdefault("ITK_NIFTI_SFORM_PERMISSIVE", "1")

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from cinema.classification.dataset import EndDiastoleEndSystoleDataset, get_image_transforms
from monai.transforms import Compose, ScaleIntensityd, SpatialPadd
from omegaconf import OmegaConf

PHASES = ("ed", "es")


def read_volume(path):
    """NIfTI volume as a numpy array in (x, y, z) order."""
    return np.transpose(sitk.GetArrayFromImage(sitk.ReadImage(str(path))))


def load_cinema_config(cfg):
    """CineMA training configuration of the dataset, pointed at the local data."""
    package = importlib.import_module(f"cinema.classification.{cfg.spec.name}")
    config = OmegaConf.load(Path(inspect.getfile(package)).resolve().parent / "config.yaml")
    config.data.dir = str(cfg.data_root)
    config.model.views = cfg.spec.view
    config.seed = cfg.model_seed
    classes = tuple(config.data[config.data.class_column])
    if classes != cfg.spec.classes:
        raise RuntimeError(f"{cfg.dataset} class mismatch:\nCineMA: {classes}\nSemCG:  {cfg.spec.classes}")
    return config


def pad_to_image(segments, image, pid):
    """Zero-pad masks at the bottom/right to the (padded) image grid."""
    dh = image.shape[-2] - segments.shape[-2]
    dw = image.shape[-1] - segments.shape[-1]
    if dh < 0 or dw < 0:
        raise RuntimeError(f"Mask larger than image for {pid}: {segments.shape} vs {image.shape}")
    return F.pad(segments, (0, dw, 0, dh)) if dh or dw else segments


# ============================================================
# M&Ms-2: single long-axis 4-chamber slice
# ============================================================

class MNMS2Dataset(torch.utils.data.Dataset):
    def __init__(self, split, metadata, transform, cfg, cinema_config):
        self.split = split
        self.view = cfg.spec.view
        self.data_dir = cfg.data_root / split
        self.base = EndDiastoleEndSystoleDataset(data_dir=self.data_dir, meta_df=metadata.reset_index(drop=True), class_col=cinema_config.data.class_column, classes=list(cfg.spec.classes), views=self.view, transform=transform)
        self.images = [f"{split}/{pid}" for pid in self.base.meta_df["pid"].astype(str)]

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        sample = self.base[index]
        pid = str(sample["pid"])
        segments = torch.stack([torch.from_numpy(read_volume(self.data_dir / pid / f"{pid}_{self.view}_{phase}_gt.nii.gz")[..., 0].astype(np.int64)) for phase in PHASES])
        image = sample[f"{self.view}_image"]
        return image, pad_to_image(segments, image, pid), {"pid": pid, "pathology": sample["class"], "orig_shape": tuple(segments.shape[-2:])}


def mnms2_splits(cfg):
    splits = {split: pd.read_csv(cfg.data_root / f"{split}_metadata.csv", dtype={"pid": str}) for split in ("train", "val", "test")}
    return {split: frame[frame["pathology"].isin(cfg.spec.classes)].reset_index(drop=True) for split, frame in splits.items()}


def mnms2_datasets(cfg):
    config = load_cinema_config(cfg)
    splits = mnms2_splits(cfg)
    _, transform = get_image_transforms(config)
    return {split: MNMS2Dataset(split, frame, transform, cfg, config) for split, frame in splits.items()}, splits


# ============================================================
# ACDC: central short-axis slice
# ============================================================

def central_slice_index(n_slices):
    """Zero-based index floor((S - 1) / 2) of the central slice (Appendix C)."""
    if n_slices < 1:
        raise RuntimeError("No SAX slices.")
    return (n_slices - 1) // 2


class ACDCDataset(torch.utils.data.Dataset):
    def __init__(self, split, metadata, transform, cfg):
        self.split = split
        # ACDC validation patients come from the official training directory.
        self.data_dir = cfg.data_root / ("train" if split == "val" else split)
        self.metadata = metadata.reset_index(drop=True)
        self.transform = transform
        self.images = [f"{split}/{pid}" for pid in self.metadata["pid"].astype(str)]

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        row = self.metadata.iloc[int(index)]
        pid = str(row["pid"])
        volumes = [read_volume(self.image_path(pid, phase)).astype(np.float32, copy=False) for phase in PHASES]
        slice_index = central_slice_index(min(int(row["n_slices"]), volumes[0].shape[-1], volumes[1].shape[-1]))
        sample = {"pid": pid, "class": str(row["pathology"]), "sax_image": torch.from_numpy(np.stack([volume[..., slice_index] for volume in volumes], axis=0))}
        image = self.transform(sample)["sax_image"]
        segments = torch.stack([torch.from_numpy(read_volume(self.data_dir / pid / f"{pid}_sax_{phase}_gt.nii.gz")[..., slice_index].astype(np.int64)) for phase in PHASES])
        return image, pad_to_image(segments, image, pid), {"pid": pid, "pathology": sample["class"], "slice_index": slice_index, "orig_shape": tuple(segments.shape[-2:])}

    def image_path(self, pid, phase):
        path = self.data_dir / pid / f"{pid}_sax_{phase}.nii.gz"
        if not path.is_file():
            raise FileNotFoundError(path)
        return path


def acdc_eval_transform(config):
    patch_size = tuple(int(value) for value in config.data.sax.patch_size[:2])
    return Compose([ScaleIntensityd(keys="sax_image"), SpatialPadd(keys="sax_image", spatial_size=patch_size, method="end", lazy=True)])


def acdc_splits(cfg):
    """Official test split; validation = ``val_patients_per_class`` patients per class sampled from training."""
    development = pd.read_csv(cfg.data_root / "train_metadata.csv", dtype={"pid": str})
    test = pd.read_csv(cfg.data_root / "test_metadata.csv", dtype={"pid": str})
    val_pids = development.groupby("pathology", group_keys=False).sample(n=cfg.spec.val_patients_per_class, random_state=cfg.split_seed)["pid"].astype(str).tolist()
    is_val = development["pid"].astype(str).isin(val_pids)
    return {"train": development[~is_val].reset_index(drop=True), "val": development[is_val].reset_index(drop=True), "test": test.reset_index(drop=True)}


def acdc_datasets(cfg):
    transform = acdc_eval_transform(load_cinema_config(cfg))
    splits = acdc_splits(cfg)
    return {split: ACDCDataset(split, frame, transform, cfg) for split, frame in splits.items()}, splits


# ============================================================
# M&Ms-2: central short-axis slice (same input policy as ACDC)
# ============================================================

class MNMS2SAXDataset(ACDCDataset):
    def __init__(self, split, metadata, transform, cfg):
        super().__init__(split, metadata, transform, cfg)
        self.data_dir = cfg.data_root / split


def mnms2_sax_datasets(cfg):
    transform = acdc_eval_transform(load_cinema_config(cfg))
    splits = mnms2_splits(cfg)
    return {split: MNMS2SAXDataset(split, frame, transform, cfg) for split, frame in splits.items()}, splits


# ============================================================
# Public interface
# ============================================================

def validate_splits(splits, cfg):
    """Patient counts and classes match ``DatasetSpec`` and no patient is in two splits."""
    for split, frame in splits.items():
        if len(frame) != cfg.spec.split_sizes[split]:
            raise RuntimeError(f"{cfg.dataset} {split}: {len(frame)} patients, expected {cfg.spec.split_sizes[split]}")
        observed = set(frame["pathology"].astype(str).unique())
        if observed != set(cfg.spec.classes):
            raise RuntimeError(f"{cfg.dataset} {split} classes {sorted(observed)} != {sorted(cfg.spec.classes)}")
    ids = {split: set(frame["pid"].astype(str)) for split, frame in splits.items()}
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        if ids[first] & ids[second]:
            raise RuntimeError(f"Patient overlap between {first} and {second}.")


def load_datasets(cfg):
    """Train, validation and test datasets of ``cfg.dataset``."""
    if not cfg.data_root.is_dir():
        raise FileNotFoundError(f"{cfg.dataset} dataset not found: {cfg.data_root}")
    datasets, splits = {"acdc": acdc_datasets, "mnms2": mnms2_datasets, "mnms2_sax": mnms2_sax_datasets}[cfg.dataset](cfg)
    validate_splits(splits, cfg)
    print(f"Loaded {cfg.dataset.upper()}: " + ", ".join(f"{split}={len(dataset)}" for split, dataset in datasets.items()))
    return datasets["train"], datasets["val"], datasets["test"]


def evaluation_cohort(val_dataset, test_dataset, train_dataset, cfg):
    """The manuscript's "Test" cohort: official validation + official test, minus any training patient.

    The official test split is therefore not held out from the graph analysis.
    """
    cohort = torch.utils.data.ConcatDataset([val_dataset, test_dataset])
    cohort.images = val_dataset.images + test_dataset.images
    if len(cohort) != cfg.spec.split_sizes["eval"]:
        raise RuntimeError(f"Expected {cfg.spec.split_sizes['eval']} evaluation patients, found {len(cohort)}")
    train_images = set(train_dataset.images)
    keep = [index for index, image in enumerate(cohort.images) if image not in train_images]
    print(f"[{cfg.dataset}] evaluation cohort: val ({len(val_dataset)}) + test ({len(test_dataset)}) -> {len(keep)} after removing training patients")
    return torch.utils.data.Subset(cohort, keep)


def sequential_loader(dataset, cfg):
    """Unshuffled loader, so that clean and ablated predictions pair the same inputs."""
    return torch.utils.data.DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
