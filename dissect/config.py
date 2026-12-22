"""Every parameter, seed and dataset definition of the dissection study.

Values that differ from the written protocol are marked ``CHANGED`` with the reason;
docs/DEVIATIONS.md lists them together.
"""

import dataclasses
import functools
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from semcg.config import SemCGConfig

DISSECT_DATASETS = ("acdc", "mnms2_sax")

# Arrays are stored as (x, y). Geometry needs the standard display (anterior up, RV on the image left):
# ACDC slices must be transposed, M&Ms-2 slices already are in display order (verified by eye, see orientation_check.png).
DISPLAY_TRANSPOSE = {"acdc": True, "mnms2_sax": False}


# Classes a clinician would link to each structure (H7). Not yet confirmed by a cardiologist.
EXPECTED_LINKS = {
    "acdc": {"MYO": ("HCM",), "LV": ("DCM", "MINF"), "RV": ("RV",)},
    "mnms2_sax": {"MYO": ("HCM",), "LV": ("LV",), "RV": ("ARR", "FALL", "CIA")},
}


@dataclass(frozen=True)
class DissectConfig:
    dataset: str = "acdc"
    model_seed: int = 0

    # Concept bank (C1)
    border_band_px: int = 2
    contact_px: int = 2
    insertion_disc_px: int = 3
    ring_px: int = 6
    min_concept_px: int = 10

    # Thresholds
    alpha: float = 0.005
    strict_threshold: bool = True  # CHANGED: B = [A > T] as in Bau et al.; SemCG's ">=" switches every pixel on when T = 0
    quantile_grid: tuple = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
    n_activation_ranges: int = 3
    iou_detector_cutoff: float = 0.04
    degenerate_fraction: float = 0.5  # a unit whose mask covers more of the image than this carries no localisation

    # Calibration (C2)
    n_permutations: int = 10000  # CHANGED from 1000: BH over ~20k pairs needs p-values well below 1e-3
    fdr_q: float = 0.05
    ciou_margin: float = 0.02
    permutation_seed: int = 11
    n_bootstrap: int = 1000
    bootstrap_seed: int = 5

    # Image-shift test (added): does a unit follow the heart when the image is translated?
    shift_px: int = 32

    # Metric audit (C3)
    oracle_noise: tuple = (0.0, 0.25, 0.5, 1.0)
    oracle_blur_sigma: tuple = (0.0, 1.0)
    oracle_grids: tuple = (6, 12, 24, 48)  # CHANGED from 7/14/28/56: the inputs are 192 px, not 224 px
    oracle_seed: int = 0
    auc_bins: int = 512

    # Net2Vec (C4)
    probe_iterations: int = 300
    probe_l1_grid: tuple = (0.0, 1e-5, 2.78e-5, 7.74e-5, 2.15e-4, 5.99e-4, 1.67e-3, 4.64e-3, 1.29e-2, 3.59e-2, 1e-1)
    probe_min_grid: int = 12  # probes are trained on maps of 12-24 cells and scored at mask resolution
    probe_max_grid: int = 24
    probe_val_fraction: float = 0.2
    probe_seed: int = 0

    # Compositions (C4)
    max_length: int = 3

    # Modulation and ablation (C5)
    n_label_permutations: int = 1000
    modulation_seed: int = 3
    n_random_sets: int = 10000  # CHANGED from 1000: Holm over concept x class needs p-values below 1e-3
    min_group_units: int = 3
    ablation_seed: int = 2

    # Execution
    unit_chunk: int = 32
    output_root: str = "dissect_outputs"

    def __post_init__(self):
        if self.dataset not in DISSECT_DATASETS:
            raise ValueError(f"Unknown dataset {self.dataset!r}. Choose one of {DISSECT_DATASETS}.")

    @property
    def semcg(self):
        return SemCGConfig(dataset=self.dataset, model_seed=self.model_seed)

    @property
    def output_dir(self):
        return Path(self.output_root) / self.dataset

    def layer_dir(self, model, layer):
        return self.output_dir / model / f"seed_{self.model_seed}" / layer.removeprefix("encoder.")

    def replace(self, **changes):
        return dataclasses.replace(self, **changes)

    def to_json(self):
        return dataclasses.asdict(self)


@functools.lru_cache(None)  # fixed for the whole run, even if a file is edited meanwhile
def code_version():
    """Git commit when the project is a repository, and always a hash of the source files."""
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted([*root.glob("*.py"), *root.parent.glob("semcg/*.py")]):
        digest.update(path.name.encode() + path.read_bytes())
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None
    return {"git_commit": commit, "source_sha256": digest.hexdigest()[:16]}


def write_config(cfg, folder, filename="config.json", **extra):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / filename).write_text(json.dumps({**cfg.to_json(), **code_version(), **extra}, indent=2, default=str))
