"""Concept-bank outputs: concepts.npz, concept_stats.csv (Table T2) and the orientation overlay."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .concept_bank import ADJACENT, CONCEPTS, INDEX, PARENT, group_of
from .config import DISPLAY_TRANSPOSE, write_config


def concept_stats(fit, report, cfg):
    """One row per concept: area, presence and the mean number of layer cells it covers (area / cell size)."""
    masks = np.concatenate([fit.bank.masks, report.bank.masks])
    present = np.concatenate([fit.bank.present, report.bank.present])
    valid = np.concatenate([fit.valid, report.valid])
    area = masks.sum(axis=(2, 3))
    rows = []
    for c, name in enumerate(CONCEPTS):
        row = {"concept": name, "parent": PARENT.get(name, ""), "group": group_of(name), "present_pct": 100 * present[:, c].mean(), "area_px": area[present[:, c], c].mean(), "area_fraction": area[:, c].sum() / valid.sum()}
        tensor = torch.from_numpy(masks[:, c]).float()[:, None]
        for grid in cfg.oracle_grids:
            cells = F.adaptive_avg_pool2d(tensor, grid)
            row[f"cells_{grid}"] = float(cells.sum() / max(present[:, c].sum(), 1))
            row[f"majority_cells_{grid}"] = float((cells >= 0.5).sum() / max(present[:, c].sum(), 1))
        rows.append(row)
    return pd.DataFrame(rows)


def orientation_check(cohort, cfg, path, n=20, seed=0):
    """AHA segment numbers and insertion points of ``n`` random patients, in display orientation."""
    pick = np.sort(np.random.default_rng(seed).choice(len(cohort), min(n, len(cohort)), replace=False))
    show = (lambda a: a.T) if DISPLAY_TRANSPOSE[cfg.dataset] else (lambda a: a)
    colors = plt.get_cmap("tab10")
    fig, axes = plt.subplots(5, 8, figsize=(20, 13))
    for position, index in enumerate(pick):
        for p, phase in enumerate(("ED", "ES")):
            ax = axes[position // 4, (position % 4) * 2 + p]
            ax.imshow(show(cohort.images[index, p].numpy()), cmap="gray")
            for number in range(7, 13):
                mask = show(cohort.bank.masks[index, INDEX[f"AHA{number}_{phase}"]])
                if mask.any():
                    ax.imshow(np.where(mask, number - 7, np.nan), cmap=colors, vmin=0, vmax=9, alpha=0.45, interpolation="nearest")
                    y, x = np.nonzero(mask)
                    ax.text(x.mean(), y.mean(), number, color="w", fontsize=9, ha="center", va="center", weight="bold")
            for end, color in (("ant", "cyan"), ("inf", "yellow")):
                mask = show(cohort.bank.masks[index, INDEX[f"RVIP_{end}_{phase}"]])
                if mask.any():
                    ax.contour(mask, [0.5], colors=color, linewidths=1.5)
            rv = show(cohort.bank.masks[index, INDEX[f"RV_{phase}"]])
            if rv.any():
                ax.contour(rv, [0.5], colors="w", linewidths=0.6)
            ax.set_title(f"{cohort.pids[index]} {cohort.classes[cohort.labels[index]]} {phase}", fontsize=8)
            ax.set(xlim=(35, 155), ylim=(155, 35))
            ax.axis("off")
    fig.suptitle(f"{cfg.dataset}: AHA 7 anterior, 8 anteroseptal, 9 inferoseptal, 10 inferior, 11 inferolateral, 12 anterolateral; cyan = anterior, yellow = inferior RV insertion")
    fig.tight_layout()
    fig.savefig(path, dpi=75)
    plt.close(fig)


def run_concepts(fit, report, cfg):
    out = cfg.output_dir
    write_config(cfg, out)
    for name, cohort in (("fit", fit), ("report", report)):
        np.savez_compressed(out / f"concepts_{name}.npz", packed=np.packbits(cohort.bank.masks, axis=-1), shape=cohort.bank.masks.shape, present=cohort.bank.present, names=np.array(CONCEPTS), pids=np.array(cohort.pids), labels=cohort.labels, vendors=np.array(cohort.vendors))
    (out / "concept_hierarchy.json").write_text(json.dumps({"parent": PARENT, "adjacent": sorted(sorted(pair) for pair in ADJACENT)}, indent=2))
    stats = concept_stats(fit, report, cfg)
    stats.to_csv(out / "concept_stats.csv", index=False)
    orientation_check(report, cfg, out / "orientation_check.png")
    valid_aha = {phase: 100 * np.mean(np.r_[fit.bank.present[:, INDEX[f"septum_{phase}"]], report.bank.present[:, INDEX[f"septum_{phase}"]]]) for phase in ("ED", "ES")}
    print(f"[{cfg.dataset}] images with valid AHA segments: " + ", ".join(f"{phase} {value:.1f}%" for phase, value in valid_aha.items()))
    return stats
