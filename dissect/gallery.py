"""Figures that show images: the concept bank (F2) and example units (F3)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

from semcg.models import load_classifier

from .concept_bank import INDEX
from .config import DISPLAY_TRANSPOSE, DissectConfig
from .data import load_cohorts
from .layers import extract_layers
from .pipeline import label_thresholds, load_scores, read_units
from .reporting import AQUA, BLUE, DATASET_NAME, MAGENTA, MODEL_NAME, MUTED, ORANGE, YELLOW, save, title

PANELS = (
    ("Structures", (("LV", BLUE), ("MYO", ORANGE), ("RV", AQUA))),
    ("Parents", (("LVepi", BLUE), ("heart", ORANGE))),
    ("Borders", (("endo_border", BLUE), ("epi_border", ORANGE), ("RV_border", AQUA))),
    ("Walls, insertions", (("septum", BLUE), ("free_wall", ORANGE), ("RVIP_ant", MAGENTA), ("RVIP_inf", YELLOW))),
    ("AHA 7-12", tuple((f"AHA{i}", c) for i, c in zip(range(7, 13), (BLUE, ORANGE, AQUA, YELLOW, MAGENTA, "#008a17")))),
    ("Control ring", (("ring", MUTED),)),
)
WINDOW = slice(28, 164)


def shown(array, dataset):
    array = np.asarray(array)
    return (array.T if DISPLAY_TRANSPOSE[dataset] else array)[WINDOW, WINDOW]


def overlay(ax, mask, color, alpha=0.55):
    rgba = np.zeros((*mask.shape, 4))
    rgba[mask] = (*matplotlib.colors.to_rgb(color), alpha)
    ax.imshow(rgba, interpolation="nearest")


def clean(ax):
    ax.set(xticks=[], yticks=[])
    ax.grid(False)
    ax.spines[:].set_visible(False)


def figure_bank(cohort, cfg, out, diagnosis="NOR"):
    """F2: every concept on one patient with the median heart size of ``diagnosis``, at ED and ES."""
    members = np.nonzero(cohort.labels == cohort.classes.index(diagnosis))[0]
    size = cohort.bank.masks[members, INDEX["heart_ED"]].sum((1, 2))
    i = members[np.argsort(size)[len(size) // 2]]
    fig, axes = plt.subplots(2, 7, figsize=(13, 4.1), gridspec_kw={"wspace": 0.04, "hspace": 0.08})
    for row, phase in enumerate(("ED", "ES")):
        for column, (name, concepts) in enumerate(PANELS):
            ax = axes[row, column]
            ax.imshow(shown(cohort.images[i, row], cfg.dataset), cmap="gray")
            for concept, color in concepts:
                overlay(ax, shown(cohort.bank.masks[i, INDEX[f"{concept}_{phase}"]], cfg.dataset), color)
            clean(ax)
            if row == 0:
                title(ax, name)
        axes[row, 0].set_ylabel(phase, fontsize=10)
        ax = axes[row, 6]
        ax.imshow(shown(cohort.images[i, row], cfg.dataset), cmap="gray")
        for concept, color in ((("LV_contraction", BLUE), ("RV_contraction", AQUA)) if row == 0 else (("MYO_thickening", ORANGE),)):
            overlay(ax, shown(cohort.bank.masks[i, INDEX[concept]], cfg.dataset), color)
        clean(ax)
        title(ax, "Contraction" if row == 0 else "MYO thickening")
    save(fig, out, f"F2_concept_bank_{cfg.dataset}")


def pick_units(units, controls):
    """One clear example of each behaviour, preferring units with a strong default IoU."""
    table = units.assign(verdict=controls["motion_verdict"])
    chosen = []
    rules = (("Calibrated detector, moves with the image", (table["area_category"] == "concept") & (table["verdict"] == "moves"), "area_ciou", False),
             ("Fails calibration, yet moves with the image", (table["area_category"] == "location") & (table["verdict"] == "moves"), "area_naive_iou", False),
             ("Fails calibration and has a fixed position", table["area_category"].isin(("location", "unaligned")) & (table["verdict"] == "stays"), "area_naive_iou", False))
    for name, rule, column, ascending in rules:
        part = table[rule].sort_values(column, ascending=ascending)
        if len(part):
            chosen.append((name, int(part.iloc[0]["unit"])))
    return chosen


def figure_units(cohort, cfg, out, tag="resnet34", layer="encoder.layer4", n=5):
    """F3: patients that activate each unit most, with the label's outline and the unit's area-matched mask."""
    folder = cfg.layer_dir(tag, layer)
    units, scores = read_units(folder), load_scores(folder)
    import pandas as pd

    controls = pd.read_csv(folder / "controls.csv")
    _, (concept, limit) = label_thresholds(units, scores, cfg)
    maps = extract_layers(load_classifier(tag, cfg.semcg), cohort.images, [layer], torch.device("cpu"))[layer]
    chosen = pick_units(units, controls)
    fig, axes = plt.subplots(len(chosen), n + 1, figsize=(2.1 * (n + 1), 2.45 * len(chosen)), gridspec_kw={"wspace": 0.04, "hspace": 0.28}, squeeze=False)
    for row, (name, unit) in enumerate(chosen):
        values = torch.nn.functional.interpolate(maps[:, unit : unit + 1], size=cohort.images.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        info, c = units.iloc[unit], concept[unit]
        label = info["area_label"] if info["area_category"] == "concept" else info["area_naive_label"]
        phase = 1 if label.endswith("ES") or label == "MYO_thickening" else 0
        axes[row, 0].imshow(shown(values.mean(0), cfg.dataset), cmap="gray")
        axes[row, 0].contour(shown(cohort.bank.masks[:, c].mean(0), cfg.dataset), [0.5], colors=[AQUA], linewidths=1.5)
        axes[row, 0].set_xlabel("mean activation + mean mask", fontsize=7, color=MUTED)
        for column, i in enumerate(values.amax((1, 2)).argsort(descending=True)[:n].tolist(), start=1):
            ax = axes[row, column]
            ax.imshow(shown(cohort.images[i, phase], cfg.dataset), cmap="gray")
            overlay(ax, shown(values[i] > float(limit[unit]), cfg.dataset), ORANGE, 0.35)
            mask = shown(cohort.bank.masks[i, c], cfg.dataset)
            if mask.any():
                ax.contour(mask, [0.5], colors=[AQUA], linewidths=1.3)
            ax.set_xlabel(f"{cohort.classes[cohort.labels[i]]}", fontsize=7, color=MUTED)
        for ax in axes[row]:
            clean(ax)
        p = f"p = {info['area_p']:.1g}" if info["area_p"] > 1.01e-4 else "p <= 1e-4"
        title(axes[row, 0], f"{name}: unit {unit}, {label}, IoU {info['area_iou']:.2f}, cIoU {info['area_ciou']:.2f}, {p}, motion index {controls['motion'][unit]:+.2f}")
    fig.legend(handles=[Line2D([], [], color=AQUA, lw=2, label="concept mask"), Line2D([], [], color=ORANGE, lw=6, alpha=0.5, label="unit active")], loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.04))
    fig.suptitle(f"{DATASET_NAME[cfg.dataset]}, {MODEL_NAME[tag]}, {layer.removeprefix('encoder.')}", x=0.12, y=0.95, ha="left", fontsize=10, color=MUTED)
    save(fig, out, f"F3_units_{cfg.dataset}")


def write_galleries(root):
    out = Path(root) / "paper"
    for dataset in DATASET_NAME:
        cfg = DissectConfig(dataset=dataset, output_root=str(root))
        if not (cfg.layer_dir("resnet34", "encoder.layer4") / "controls.csv").exists():
            continue
        _, report = load_cohorts(cfg)
        figure_bank(report, cfg, out)
        figure_units(report, cfg, out)
