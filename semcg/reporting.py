"""Output files of a run and the manuscript's tables and figures built from them.

``save_model_outputs`` and ``save_run_tables`` keep the file names, keys and columns
of the original pipeline; ``{tag}_clusters.csv`` and ``{tag}_thresholds.csv`` are new.
The ``table*``/``figure*`` functions read only saved outputs (and, for Figure 5, the
classifier evaluation files of the architecture bank).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .composition import cluster_composition
from .concepts import CONCEPT_NAMES, concept_names, dominant_concept_counts

DATASET_LABELS = {"acdc": "ACDC", "mnms2": "M&Ms-2"}
VOCABULARY_LABELS = {"anatomy": "Anatomy", "phase": "Phase", "anatomy_phase": "Anatomy × Phase"}
PRETTY = {
    "resnet18": "ResNet-18", "resnet34": "ResNet-34", "resnet50": "ResNet-50",
    "densenet121": "DenseNet-121", "densenet161": "DenseNet-161",
    "mobilenet_v3_small": "MobileNetV3-S", "mobilenet_v3_large": "MobileNetV3-L",
    "efficientnet_b0": "EfficientNet-B0", "efficientnet_b3": "EfficientNet-B3",
    "convnext_tiny": "ConvNeXt-T", "convnext_small": "ConvNeXt-S",
}
TABLE1_ORDER = ("convnext_tiny", "resnet50", "densenet121", "efficientnet_b3", "mobilenet_v3_large", "efficientnet_b0", "mobilenet_v3_small", "resnet18", "resnet34", "densenet161")
TABLE2_ORDER = ("resnet18", "resnet34", "resnet50", "densenet121", "densenet161", "mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0", "efficientnet_b3", "convnext_tiny")
FIGURE5_ORDER = ("resnet18", "resnet34", "resnet50", "densenet121", "densenet161", "efficientnet_b0", "efficientnet_b3", "mobilenet_v3_small", "mobilenet_v3_large", "convnext_tiny")
FIGURE2_ARCHITECTURES = ("resnet34", "densenet121", "mobilenet_v3_large", "convnext_tiny")
FIGURE3_HIGHLIGHT = ("resnet34", "densenet121")

# Validated categorical palette (fixed slot order); text stays in neutral inks.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
MUTED = "#b4b4b4"
TEXT = "#333333"
STYLE = {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT, "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "pdf.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight"}


# ============================================================
# Per-model tables (same rows, keys and rounding as the original pipeline)
# ============================================================

def granularity_rows(result, cfg):
    """One row per vocabulary: alignment and partition statistics of the same labelled neurons."""
    rows = []
    for name, analysis in result.vocabularies.items():
        counts = dominant_concept_counts(analysis.profiles, result.labelled, concept_names(name))
        fixed, density = analysis.statistics, analysis.density_statistics
        rows.append({
            "tag": result.tag, "dataset": cfg.dataset, "semantic_level": name,
            "n_labeled": int(result.labelled.sum()), "n_effective_classes": len(counts), "dominant_counts": json.dumps(counts),
            "alignment_train_r": analysis.alignment_train.r, "alignment_train_z": analysis.alignment_train.z, "alignment_train_p": analysis.alignment_train.p,
            "alignment_eval_r": analysis.alignment_eval.r, "alignment_eval_z": analysis.alignment_eval.z, "alignment_eval_p": analysis.alignment_eval.p,
            "eval_purity": fixed["purity"], "eval_purity_z": fixed["purity_z"], "eval_ami": fixed["ami"], "eval_ami_z": fixed["ami_z"],
            "eval_assort": fixed["assort"], "eval_assort_z": fixed["assort_z"], "eval_soft_delta": fixed["soft_delta"], "eval_soft_z": fixed["soft_z"],
            "eval_alignment_tau_r": fixed["alignment_tau_r"], "eval_alignment_tau_z": fixed["alignment_tau_z"], "eval_modularity": fixed["modularity"],
            "dm_ami_z": density["ami_z"], "dm_assort_z": density["assort_z"], "dm_soft_z": density["soft_z"], "dm_modularity": density["modularity"],
        })
    return pd.DataFrame(rows)


def granularity_summary(result):
    """Rounded per-vocabulary columns appended to the summary row."""
    summary = {}
    prefixes = {"anatomy": "sem_anatomy", "phase": "sem_phase", "anatomy_phase": "sem_joint"}
    for name, analysis in result.vocabularies.items():
        prefix, fixed, density = prefixes[name], analysis.statistics, analysis.density_statistics
        summary.update({
            f"{prefix}_n_classes": len(dominant_concept_counts(analysis.profiles, result.labelled, concept_names(name))),
            f"{prefix}_alignment_r": round(float(analysis.alignment_eval.r), 4), f"{prefix}_alignment_z": round(float(analysis.alignment_eval.z), 4),
            f"{prefix}_ami_z": round(float(fixed["ami_z"]), 4), f"{prefix}_assort_z": round(float(fixed["assort_z"]), 4), f"{prefix}_soft_z": round(float(fixed["soft_z"]), 4),
            f"{prefix}_dm_ami_z": round(float(density["ami_z"]), 4), f"{prefix}_dm_assort_z": round(float(density["assort_z"]), 4), f"{prefix}_dm_soft_z": round(float(density["soft_z"]), 4),
        })
    return summary


def ablation_summary(ablation):
    """Mean cluster/random KL ratio and burden specificity over tested clusters (NaN without ablation)."""
    if ablation is None or not len(ablation):
        return np.nan, np.nan, np.nan
    specificity = float(ablation["specificity"].mean()) if "specificity" in ablation else np.nan
    ratio = float(ablation["spec_ratio"].mean()) if "spec_ratio" in ablation else np.nan
    return round(float((ablation["kl"] / ablation["rnd"]).mean()), 2), round(specificity, 4) if np.isfinite(specificity) else np.nan, round(ratio, 2) if np.isfinite(ratio) else np.nan


def summary_row(result, cfg):
    """The model's row of ``summary.csv``."""
    main, fixed, density = result.main, result.main.statistics, result.main.density_statistics
    kl_ratio, specificity, specificity_ratio = ablation_summary(result.ablation)
    return {
        "dataset": cfg.dataset, "tag": result.tag, "layer": result.layer, "validation_source": "official_val_plus_test",
        "n_train": result.n_train, "n_eval": result.n_eval, "n_filters": result.S.shape[0], "n_labeled": int(result.labelled.sum()),
        "edge_reliability": round(float(result.edge_reliability), 4),
        "alignment_train_r": round(float(main.alignment_train.r), 4), "alignment_train_z": round(float(main.alignment_train.z), 4), "alignment_train_p": float(main.alignment_train.p),
        "alignment_eval_r": round(float(main.alignment_eval.r), 4), "alignment_eval_z": round(float(main.alignment_eval.z), 4), "alignment_eval_p": float(main.alignment_eval.p),
        **{f"eval_{key}": round(fixed[key], 4) for key in ("purity", "purity_z", "ami", "ami_z", "assort", "assort_z", "soft_delta", "soft_z", "alignment_tau_r", "modularity")},
        "eval_n_comm": fixed["n_comm"], "tau_dm": round(float(result.theta_density), 4), "dm_n_edges": density["n_edges"],
        **{f"dm_{key}": round(density[key], 4) for key in ("ami_z", "assort_z", "soft_z", "modularity")},
        "ami_seed_mean": round(result.stability.ami_mean, 4), "ami_seed_sd": round(result.stability.ami_sd, 4), "partition_stability": round(result.stability.partition_stability, 4),
        "pos_area_z": result.area.get("positive", (0, 0, np.nan, 0))[2], "anti_area_z": result.area.get("anti", (0, 0, np.nan, 0))[2],
        "abl_kl_ratio": kl_ratio, "abl_spec_mean": specificity, "abl_spec_ratio": specificity_ratio,
        "minutes": result.minutes,
        **granularity_summary(result),
    }


def save_model_outputs(result, cfg, prefix=None):
    """Write one model's arrays and tables to ``cfg.output_dir``.

    ``prefix`` defaults to the tag; pass e.g. ``f"{tag}_{layer}"`` when analysing several layers.
    """
    output_dir = cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = prefix or result.tag
    views = {name: analysis.profiles for name, analysis in result.vocabularies.items()}
    np.savez_compressed(output_dir / f"{prefix}_scag.npz", X=result.S, labeled=result.labelled, R_train=result.R_train.astype(np.float32), R_eval=result.R_eval.astype(np.float32), Q=result.Q.astype(np.float32), X_anatomy=views["anatomy"], X_phase=views["phase"], X_anatomy_phase=views["anatomy_phase"])
    granularity_rows(result, cfg).to_csv(output_dir / f"{prefix}_semantic_granularity.csv", index=False)
    if result.enrichment is not None:
        result.enrichment.to_csv(output_dir / f"{prefix}_enrichment.csv", index=False)
    if result.ablation is not None:
        result.ablation.to_csv(output_dir / f"{prefix}_ablation.csv", index=False)
    result.semcg.membership(dict(enumerate(CONCEPT_NAMES))).to_csv(output_dir / f"{prefix}_clusters.csv", index=False)
    pd.DataFrame({"neuron": np.arange(len(result.thresholds)), "tau": result.thresholds, "labelled": result.labelled}).to_csv(output_dir / f"{prefix}_thresholds.csv", index=False)


def save_run_tables(summaries, granularity_tables, output_dir):
    """``summary.csv`` and ``semantic_granularity_all.csv`` over the models run so far."""
    pd.DataFrame(summaries).to_csv(Path(output_dir) / "summary.csv", index=False)
    pd.concat(granularity_tables, ignore_index=True).to_csv(Path(output_dir) / "semantic_granularity_all.csv", index=False)


# ============================================================
# Manuscript tables and figures from saved outputs
# ============================================================

def read_model_tables(outputs_root, dataset, kind):
    """Concatenate ``{tag}_{kind}.csv`` of every model of a dataset, with a ``tag`` column."""
    frames = [pd.read_csv(path).assign(tag=path.name[: -len(f"_{kind}.csv")]) for path in sorted((Path(outputs_root) / dataset).glob(f"*_{kind}.csv"))]
    return pd.concat(frames, ignore_index=True)


def table1(outputs_root, datasets=("acdc", "mnms2")):
    """Table 1: r_align per vocabulary, training ("Train") and evaluation ("Test") cohorts."""
    columns = {}
    for dataset in datasets:
        granularity = pd.read_csv(Path(outputs_root) / dataset / "semantic_granularity_all.csv")
        for vocabulary in VOCABULARY_LABELS:
            rows = granularity[granularity["semantic_level"] == vocabulary].set_index("tag")
            for split, column in (("Train", "alignment_train_r"), ("Test", "alignment_eval_r")):
                columns[(DATASET_LABELS[dataset], VOCABULARY_LABELS[vocabulary], split)] = rows[column]
    table = pd.DataFrame(columns).reindex(TABLE1_ORDER)
    table.index = [PRETTY[tag] for tag in table.index]
    return table


def size_weighted_ablation(ablation):
    """Cluster-size-weighted means of Delta_KL, random KL and flip rate (%) over tested clusters."""
    weights = ablation["size"]
    return pd.Series({"Cluster KL": np.average(ablation["kl"], weights=weights), "Random KL": np.average(ablation["rnd"], weights=weights), "Flip (%)": 100 * np.average(ablation["flip"], weights=weights)})


def table2(outputs_root, datasets=("acdc", "mnms2")):
    """Table 2: size-weighted cluster ablation effect, random baseline and flip rate."""
    parts = {}
    for dataset in datasets:
        ablation = read_model_tables(outputs_root, dataset, "ablation")
        parts[DATASET_LABELS[dataset]] = ablation.groupby("tag").apply(size_weighted_ablation, include_groups=False)
    table = pd.concat(parts, axis=1).reindex(TABLE2_ORDER)
    table.index = [PRETTY[tag] for tag in table.index]
    return table


def figure3_data(outputs_root, dataset):
    """Per-cluster Delta_KL and flip rate, ranked by Delta_KL within each architecture (Figure 3)."""
    ablation = read_model_tables(outputs_root, dataset, "ablation").sort_values(["tag", "kl"], ascending=[True, False], kind="stable")
    ablation["rank"] = ablation.groupby("tag").cumcount() + 1
    return ablation[["tag", "rank", "comm", "size", "kl", "rnd", "flip"]].reset_index(drop=True)


def figure2_data(outputs_root, dataset, architectures=FIGURE2_ARCHITECTURES):
    """Share of labelled neurons per anatomy x phase concept in each cluster (Figure 2)."""
    enrichment = read_model_tables(outputs_root, dataset, "enrichment")
    frames = []
    for tag in architectures:
        shares = cluster_composition(enrichment[enrichment["tag"] == tag]).rename(columns=dict(enumerate(CONCEPT_NAMES)))
        frames.append(shares.reset_index().assign(tag=tag))
    return pd.concat(frames, ignore_index=True).fillna(0.0)


def figure5_data(results_root, specs):
    """Test ROC AUC of the 3-seed probability ensemble per architecture (Figure 5)."""
    rows = []
    for spec in specs:
        for tag in spec.architectures:
            path = Path(results_root) / "architecture_bank" / "2d" / spec.task / tag / "stacked" / "imagenet" / "probability_ensemble" / "metrics.json"
            rows.append({"dataset": spec.name, "task": spec.task, "tag": tag, "roc_auc": json.loads(path.read_text())["roc_auc"]})
    return pd.DataFrame(rows)


def latex_table(table, digits, bold_metrics=None):
    """LaTeX tabular with a dataset header row; column maxima in bold (only ``bold_metrics`` if given)."""
    def escape(text):
        return str(text).replace("&", r"\&").replace("%", r"\%")

    cells = table.map(lambda value: f"{value:.{digits}f}")
    for column in table.columns:
        if bold_metrics is not None and column[-1] not in bold_metrics:
            continue
        best = table[column] == table[column].max()
        cells.loc[best, column] = [rf"\textbf{{{value}}}" for value in cells.loc[best, column]]
    groups = pd.Series([column[0] for column in table.columns]).value_counts(sort=False)
    lines = [
        rf"\begin{{tabular}}{{l{'c' * len(table.columns)}}}", r"\toprule",
        " & ".join(["", *(rf"\multicolumn{{{n}}}{{c}}{{{escape(name)}}}" for name, n in groups.items())]) + r" \\",
        " & ".join(["Architecture", *(escape(" ".join(map(str, column[1:]))) for column in table.columns)]) + r" \\",
        r"\midrule",
        *(" & ".join([index, *row]) + r" \\" for index, row in zip(cells.index, cells.values.tolist())),
        r"\bottomrule", r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


def plot_figure2(shares, path):
    """Stacked bars of concept shares per cluster; one panel per dataset and architecture."""
    datasets = list(shares)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(FIGURE2_ARCHITECTURES), len(datasets), figsize=(3.4 * len(datasets), 1.9 * len(FIGURE2_ARCHITECTURES)), sharey=True, squeeze=False)
        for column, dataset in enumerate(datasets):
            for row, tag in enumerate(FIGURE2_ARCHITECTURES):
                ax, data = axes[row, column], shares[dataset][shares[dataset]["tag"] == tag]
                bottom = np.zeros(len(data))
                for color, concept in zip(SERIES, CONCEPT_NAMES[1:]):
                    values = data[concept].to_numpy() if concept in data else np.zeros(len(data))
                    ax.bar(np.arange(len(data)), values, bottom=bottom, color=color, edgecolor="white", linewidth=1, width=0.75, label=concept.replace("_", ""))
                    bottom += values
                ax.set_xticks(np.arange(len(data)), [f"C{int(c)}" for c in data["comm"]])
                ax.set_ylim(0, 1)
                ax.grid(axis="x", visible=False)
                ax.set_title(f"{PRETTY[tag]} — {DATASET_LABELS[dataset]}", fontsize=9, color=TEXT)
            axes[len(FIGURE2_ARCHITECTURES) // 2, 0].set_ylabel("Share of labelled neurons")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.02))
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(path)
        plt.close(fig)


def plot_figure3(ranked, path):
    """Delta_KL and flip rate against importance rank; highlighted architectures in colour, others grey."""
    datasets = list(ranked)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(datasets), 2, figsize=(7.2, 2.8 * len(datasets)), squeeze=False)
        for row, dataset in enumerate(datasets):
            data = ranked[dataset]
            for tag, group in data.groupby("tag"):
                highlighted = tag in FIGURE3_HIGHLIGHT
                style = {"color": SERIES[FIGURE3_HIGHLIGHT.index(tag)] if highlighted else MUTED, "linewidth": 2 if highlighted else 1, "marker": "o", "markersize": 4, "zorder": 3 if highlighted else 2, "label": PRETTY[tag] if highlighted else None}
                axes[row, 0].plot(group["rank"], group["kl"], **style)
                axes[row, 1].plot(group["rank"], 100 * group["flip"], **style)
            axes[row, 0].set(ylabel=f"{DATASET_LABELS[dataset]}\nΔKL", xlabel="Cluster rank by ΔKL")
            axes[row, 1].set(ylabel="Flip rate (%)", xlabel="Cluster rank by ΔKL")
        axes[0, 1].plot([], [], color=MUTED, linewidth=1, label="Other architectures")
        axes[0, 1].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def plot_figure5(auc, path):
    """Grouped bars of test ROC AUC per architecture and dataset."""
    datasets = list(dict.fromkeys(auc["dataset"]))
    width = 0.8 / len(datasets)
    x = np.arange(len(FIGURE5_ORDER))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.2, 3.0))
        for offset, (color, dataset) in enumerate(zip(SERIES, datasets)):
            values = auc[auc["dataset"] == dataset].set_index("tag")["roc_auc"].reindex(FIGURE5_ORDER).to_numpy()
            positions = x + (offset - (len(datasets) - 1) / 2) * width
            ax.bar(positions, values - 0.5, bottom=0.5, width=width * 0.92, color=color, label=DATASET_LABELS[dataset])
            for position, value in zip(positions, values):
                ax.text(position, value + 0.005, f"{value:.2f}", ha="center", va="bottom", fontsize=6.5, color=TEXT)
        ax.set_xticks(x, [PRETTY[tag] for tag in FIGURE5_ORDER], rotation=30, ha="right")
        ax.set(ylim=(0.5, 1.03), ylabel="Test ROC AUC")
        ax.grid(axis="x", visible=False)
        ax.legend(frameon=False, ncol=len(datasets), loc="lower center", bbox_to_anchor=(0.5, 1.0))
        fig.savefig(path)
        plt.close(fig)
