"""Tables T2-T5, the hypothesis table and figures F2-F9 from the files in ``dissect_outputs``."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

from .calibration import holm
from .concept_bank import GROUPS, group_of
from .config import EXPECTED_LINKS

INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e3e3e3", "#b8b8b8"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GROUP_COLOR = dict(zip(GROUPS, (BLUE, ORANGE, AQUA, YELLOW, MAGENTA)))
CATEGORY_COLOR = {"concept": BLUE, "location": ORANGE, "unaligned": NEUTRAL}
CATEGORY_NAME = {"concept": "calibrated concept detector", "location": "location-explainable (fails calibration)", "unaligned": "unaligned"}
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#0f4a96", "#6aabf1", "#efefef", "#f09a9a", "#b3262a"])
MODEL_NAME = {"mobilenet_v3_small": "MobileNetV3-S", "mobilenet_v3_large": "MobileNetV3-L", "efficientnet_b0": "EfficientNet-B0", "efficientnet_b3": "EfficientNet-B3", "resnet18": "ResNet-18", "resnet34": "ResNet-34", "resnet50": "ResNet-50", "densenet121": "DenseNet-121", "densenet161": "DenseNet-161", "convnext_tiny": "ConvNeXt-T"}
DATASET_NAME = {"acdc": "ACDC", "mnms2_sax": "M&Ms-2 SAX"}
METRIC_NAME = {"iou": "IoU (q = 0.005)", "ciou": "cIoU (q = 0.005)", "iou_area": "IoU (area-matched)", "ciou_area": "cIoU (area-matched)", "boundary": "Boundary IoU", "auc": "Pixel AUC", "auc_calibrated": "Pixel AUC, calibrated", "auprc": "AUPRC", "pearson": "Pearson", "pearson_calibrated": "Pearson, calibrated"}
SMALL_CONCEPTS = ("RV_ES", "MYO_ED", "MYO_ES", "endo_border_ED", "endo_border_ES", "epi_border_ED", "epi_border_ES", "RV_border_ED", "RV_border_ES")
TARGET_CLASS = {"acdc": {"MYO": "HCM", "LV": "DCM"}, "mnms2_sax": {"MYO": "HCM", "LV": "LV"}}

plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 220, "pdf.fonttype": 42})


class Results:
    """All per-layer tables of one dataset, with model, seed, layer, stage (1-based depth) and ``last`` columns."""

    def __init__(self, folder):
        self.folder, self.dataset = Path(folder), Path(folder).name
        self.layers = {}
        for path in self.folder.glob("*/seed_*/*/units.csv"):
            config = json.loads((path.parent / "config.json").read_text())
            self.layers[path.parent] = {"model": config["model"], "seed": config["model_seed"], "layer": config["layer"], "grid": config["layer_shape"][1], "channels": config["layer_shape"][0]}
        table = pd.DataFrame([{"path": path, **info} for path, info in self.layers.items()])
        table["order"] = table["layer"].str.extract(r"(\d+)$")[0].astype(int) + 100 * table["layer"].str.contains("norm")
        table = table.sort_values(["model", "seed", "order"])
        table["stage"] = table.groupby(["model", "seed"]).cumcount() + 1
        table["last"] = table["stage"] == table.groupby(["model", "seed"])["stage"].transform("max")
        self.index = table.drop(columns="order").reset_index(drop=True)
        self.models = [name for name in MODEL_NAME if name in set(table["model"])]
        self._cache = {}

    def load(self, name):
        if name not in self._cache:
            frames = []
            for row in self.index.itertuples():
                path = row.path / name
                if path.exists() and path.stat().st_size > 2:
                    frames.append(pd.read_csv(path, keep_default_na=False, na_values=["nan", "NaN", ""]).assign(model=row.model, seed=row.seed, layer=row.layer, stage=row.stage, grid=row.grid, last=row.last))
            self._cache[name] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        return self._cache[name]

    def table(self, name):
        path = self.folder / name
        return pd.read_csv(path, keep_default_na=False, na_values=["nan", "NaN", ""]) if path.exists() else pd.DataFrame()


# ---------------------------------------------------------------- tables


def table_architectures(r):
    """T4: last-stage detector counts per architecture (mean over seeds) and test AUC."""
    rows = r.table("summary.csv").merge(r.index[["model", "seed", "layer", "stage", "last"]], on=["model", "seed", "layer"])
    rows = rows[rows["last"]]
    columns = ["channels", "naive_detectors", "concept", "location", "location_follows", "degenerate", "area_naive_detectors", "area_concept", "area_location", "area_unaligned", "area_unique_concepts", "test_auc"]
    out = rows.groupby("model")[columns].mean().reindex(r.models)
    out.insert(0, "seeds", rows.groupby("model")["seed"].nunique())
    out["area_concept_share"] = out["area_concept"] / out["channels"]
    out["area_concept_share_sd"] = (rows["area_concept"] / rows["channels"]).groupby(rows["model"]).std()
    return out


def table_metrics(audit, stability):
    """T3: recovery and hierarchy tests of each metric, over all oracle corruptions and at the coarsest grid."""
    coarse = audit[audit["grid"] == audit["grid"].min()]
    out = pd.DataFrame({"recovery": audit.groupby("metric")["recovered"].mean(), "recovery_coarsest_grid": coarse.groupby("metric")["recovered"].mean(), "too_general_pass": audit.groupby("metric")["too_general_pass"].mean(), "too_specific_pass": audit.groupby("metric")["too_specific_pass"].mean(), "too_general_pass_coarsest": coarse.groupby("metric")["too_general_pass"].mean(), "too_specific_pass_coarsest": coarse.groupby("metric")["too_specific_pass"].mean()}).reindex(list(METRIC_NAME))
    if len(stability):
        sweep = stability[stability["to"] != "area"].groupby("rule")[["jaccard", "label_change"]].mean()
        for metric, rule in (("iou", "naive"), ("ciou", "calibrated")):
            out.loc[metric, ["threshold_jaccard", "threshold_label_change"]] = sweep.loc[rule].to_numpy()
    return out


def table_ablation(r, name="ablation.csv"):
    """T5: each group-class link at the last stage; z against random sets, tested over architectures (seed means)."""
    data = r.load(name)
    data = data[data["level"] == "group"]
    per_model = data.groupby(["concept", "class", "model"]).agg(z=("z_logit", "mean"), recall_drop=("recall_drop", "mean"), random_recall_drop=("random_recall_drop", "mean"), logit_drop=("logit_drop", "mean"), random_logit_drop=("random_logit_drop", "mean")).reset_index()
    rows = []
    for (concept, diagnosis), part in per_model.groupby(["concept", "class"]):
        runs = data[(data["concept"] == concept) & (data["class"] == diagnosis)]
        others = per_model[(per_model["concept"] == concept) & (per_model["class"] != diagnosis)].groupby("model")["z"].mean()
        specific = part.set_index("model")["z"] - others
        test = lambda x: stats.wilcoxon(x, alternative="greater").pvalue if len(x) >= 5 and np.any(x != 0) else np.nan
        rows.append({"group": concept, "class": diagnosis, "expected": diagnosis in EXPECTED_LINKS[r.dataset].get(concept, ()), "n_architectures": len(part), "n_runs": len(runs), "recall_drop": part["recall_drop"].mean(), "random_recall_drop": part["random_recall_drop"].mean(), "logit_drop": part["logit_drop"].mean(), "random_logit_drop": part["random_logit_drop"].mean(), "mean_z": part["z"].mean(), "runs_p05": (runs["p_logit"] < 0.05).mean(), "p_vs_random": test(part["z"]), "specificity_z": specific.mean(), "p_specific": test(specific)})
    out = pd.DataFrame(rows)
    for column in ("p_vs_random", "p_specific"):
        out[f"{column}_holm"] = np.nan  # stays empty with fewer than five architectures
        for flag in (True, False):
            chosen = (out["expected"] == flag) & out[column].notna()
            if chosen.any():
                out.loc[chosen, f"{column}_holm"] = holm(out.loc[chosen, column])
    return out.sort_values(["expected", "group", "class"], ascending=[False, True, True])


def semcg_alignment(path):
    """SemCG alignment per architecture (evaluation cohort, anatomy x phase vocabulary)."""
    if path is None or not Path(path).exists():
        return None
    table = pd.read_csv(path)
    return table[table["semantic_level"] == "anatomy_phase"].set_index("tag")["alignment_eval_r"]


def hypotheses(r, alignment=None):
    """H1-H7: the quantity each hypothesis names, its test, and whether the prediction held."""
    rows = []
    controls = r.load("controls.csv")
    add = lambda name, claim, result, held: rows.append({"dataset": r.dataset, "hypothesis": name, "prediction": claim, "result": result, "held": {True: "yes", False: "no", None: "not testable"}[None if held is None else bool(held)]})
    t4 = table_architectures(r)
    share = t4["location"] / t4["naive_detectors"].replace(0, np.nan)
    units = r.load("units.csv")
    if share.notna().any():
        pooled = t4["location"].sum() / t4["naive_detectors"].sum()
        add("H1", ">= 30% of default-recipe detectors at the last stage are explained by location (fail calibration)", f"{pooled:.0%} of detectors pooled; >= 30% in {(share >= 0.3).sum()}/{share.notna().sum()} architectures (mean {t4['naive_detectors'].mean():.0f} detectors per model)", pooled >= 0.3)
        detectors = units[units["last"] & (units["naive_detector"].astype(str) == "True")]
        failed_null = detectors["category_fdr"] == "location"
        null_only = failed_null.groupby(detectors["model"]).mean()
        add("H1 (null only)", "the same without the cIoU >= 0.02 margin: no concept has q < 0.05", f"{failed_null.mean():.0%} of detectors pooled; >= 30% in {(null_only >= 0.3).sum()}/{len(null_only)} architectures", failed_null.mean() >= 0.3)
        if len(controls):
            keys = ["model", "seed", "layer", "unit"]
            failed = units.loc[units["last"] & (units["category"] == "location"), keys].merge(controls, on=keys)
            verdict = failed["motion_verdict"].value_counts(normalize=True)
            add("H1b (added)", "units that fail calibration have a fixed position (their map stays when the image is shifted)", f"{verdict.get('stays', 0):.0%} stay, {verdict.get('moves', 0):.0%} move with the image (n = {len(failed)})", verdict.get("stays", 0) > 0.5)
            kept = units.loc[units["last"] & (units["area_category"] == "concept"), [*keys, "area_label"]].merge(controls, on=keys)
            survive = kept["within_area_category"] == "concept"
            same = kept.loc[survive, "area_label"].map(group_of) == kept.loc[survive, "within_area_label"].map(group_of)
            add("C2b (added)", "area-matched detectors survive a null within diagnoses", f"{survive.mean():.0%} of {len(kept)} survive ({survive.groupby(kept['model']).mean().min():.0%} to {survive.groupby(kept['model']).mean().max():.0%} per architecture); {same.mean():.0%} of these keep their structure", survive.mean() > 0.5)
    audit = r.table("oracle_audit.csv")
    if len(audit):
        t3 = table_metrics(audit, pd.DataFrame())
        add("H2", "pixel AUC fails the too-general test; IoU, Pearson and cIoU pass; cIoU recovers best on the coarsest grid", "too-general pass rate: " + ", ".join(f"{METRIC_NAME[m]} {t3.loc[m, 'too_general_pass']:.0%}" for m in ("auc", "iou", "iou_area", "ciou_area", "pearson")) + f"; best recovery on the coarsest grid: {METRIC_NAME[t3['recovery_coarsest_grid'].idxmax()]} ({t3['recovery_coarsest_grid'].max():.0%})", t3.loc["auc", "too_general_pass"] < t3.loc[["iou_area", "pearson", "ciou_area"], "too_general_pass"].min() and "ciou" in t3["recovery_coarsest_grid"].idxmax())
    small = units[(units["area_category"] == "concept") & units["area_label"].isin(SMALL_CONCEPTS)]
    if len(small):
        changed = (small["naive_label"] != small["area_label"]).mean()
        lost = (~small["naive_detector"].astype(str).eq("True")).mean()
        add("H3", "q = 0.005 changes the label of > 50% of small-concept detectors", f"{changed:.0%} get another label and {lost:.0%} are not detected at all (n = {len(small)})", changed > 0.5)
    probes = r.load("net2vec.csv")
    if len(probes):
        thin = probes[probes["concept"].str.contains("MYO_E|border")].copy()
        perfect = audit[(audit["metric"] == "ciou_area") & (audit["sigma"] == 0) & (audit["noise"] == 0) & audit["concept"].str.contains("MYO_E|border")].groupby("grid")["score"].mean() if len(audit) else pd.Series(dtype=float)
        for name, part in (("H4 (earlier stages)", thin[thin["grid"] > 6]), ("H4 (last stages)", thin[thin["grid"] == 6])):
            per_model = part.groupby("model")[["single_ciou", "combined_ciou"]].mean()  # ratio of means: single values are too close to 0 to divide
            ratio = per_model["combined_ciou"] / per_model["single_ciou"]
            limit = f"; a perfect unit reaches {perfect.loc[6]:.2f} on this grid" if "last" in name and 6 in perfect.index else ""
            add(name, "combinations beat the best single unit >= 2x in cIoU for MYO and borders", f"mean cIoU {per_model['combined_ciou'].mean():.3f} vs {per_model['single_ciou'].mean():.3f}; >= 2x in {(ratio >= 2).sum()}/{len(ratio)} architectures{limit}", (ratio >= 2).mean() > 0.5)
    summary = r.table("summary.csv").merge(r.index[["model", "seed", "layer", "stage", "last"]], on=["model", "seed", "layer"])
    summary["share"] = summary["area_concept"] / summary["channels"]
    rho = summary.groupby(["model", "seed"]).apply(lambda g: stats.spearmanr(g["stage"], g["share"])[0], include_groups=False)
    add("H5a", "the share of calibrated detectors rises with depth", f"Spearman(stage, share) > 0 in {(rho > 0).sum()}/{len(rho)} models, median {rho.median():.2f}", (rho > 0).mean() > 0.5 and rho.median() > 0)
    if alignment is not None:
        joined = pd.concat([t4["area_concept_share"], alignment.rename("alignment")], axis=1).dropna()
        if len(joined) >= 5:
            rho, p = stats.spearmanr(joined["area_concept_share"], joined["alignment"])
            add("H5b", "architectures with more calibrated detectors have higher SemCG alignment", f"Spearman {rho:.2f}, p = {p:.2f}, n = {len(joined)}", rho > 0 and p < 0.05)
    modulation = r.load("modulation.csv")
    if len(modulation):
        parts, held = [], []
        for group, target in TARGET_CLASS[r.dataset].items():
            chosen = modulation[(modulation["group"] == group) & modulation["last"]]
            significant = chosen[chosen["q"] < 0.05]
            hit = (significant["class_max"] == target).mean() if len(significant) else 0
            chance = 1 / modulation["class_max"].nunique()
            parts.append(f"{group}: {len(significant)}/{len(chosen)} modulated, {hit:.0%} of those highest in {target} (all detectors: {(chosen['class_max'] == target).mean():.0%}, chance {chance:.0%})")
            held.append(len(significant) > 0.05 * len(chosen) and hit > 0.5)
        perfect = r.table("perfect_unit_modulation.csv")
        for group, target in TARGET_CLASS[r.dataset].items():
            last = modulation[modulation["last"]].assign(hit=lambda t, target=target: t["class_max"] == target)
            own, rest = last[last["group"] == group].groupby("model")["hit"].mean(), last[last["group"] != group].groupby("model")["hit"].mean()
            ideal = f"; a perfect {group} unit on the same grid is best in {target} for {(perfect.loc[perfect['group'] == group, 'class_max'] == target).mean():.0%} of its concepts" if len(perfect) else ""
            add(f"H6 {group} (group level, added)", f"{group} detectors align best in {target} more often than other detectors do", f"{own.mean():.0%} vs {rest.mean():.0%}, higher in {(own > rest).sum()}/{len(own)} architectures{ideal}", stats.wilcoxon(own - rest, alternative="greater").pvalue < 0.05 if len(own) >= 5 else None)
        add("H6", "MYO detectors are modulated by HCM and LV detectors by LV dilation", "; ".join(parts), all(held))
    for name, file, note in (("H7", "ablation.csv", ""), ("H7 (within-diagnosis labels, added)", "controls_ablation.csv", ", labels from the null within diagnoses")):
        if len(r.load(file)):
            t5 = table_ablation(r, file)
            expected = t5[t5["expected"]]
            strong, specific = (expected["p_vs_random_holm"] < 0.05).sum(), (expected["p_specific_holm"] < 0.05).sum()
            links = ", ".join(f"{row['group']}->{row['class']} z {row.mean_z:+.1f}" for _, row in expected.iterrows())
            add(name, f"ablating a structure's detectors hurts its linked classes more than random sets do{note}", f"{strong}/{len(expected)} links beat random sets and {specific}/{len(expected)} hurt the linked class more than the other classes (Wilcoxon over architectures, Holm); {links}", strong > len(expected) / 2)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures


def save(fig, out, name):
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"{name}.{suffix}", bbox_inches="tight")
    plt.close(fig)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=9, color=INK, weight="bold")


def figure_location(r, out):
    """F4: naive vs null IoU at the last stage; what the detectors are; what they do when the image moves."""
    units, controls = r.load("units.csv"), r.load("controls.csv")
    if not len(controls):
        return
    units = units[units["last"]]
    moves = units[["model", "seed", "layer", "unit", "area_category"]].merge(controls, on=["model", "seed", "layer", "unit"])
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5), gridspec_kw={"width_ratios": [1, 1.15, 1.15], "wspace": 0.5})
    for ax, mode, name in ((axes[0], "area_", "Area-matched threshold"),):
        kept = units[units[f"{mode}category"].isin(CATEGORY_COLOR)]
        kept = kept.sample(min(len(kept), 6000), random_state=0)
        for category in ("unaligned", "location", "concept"):
            part = kept[kept[f"{mode}category"] == category]
            ax.scatter(part[f"{mode}null_iou"], part[f"{mode}iou"], s=5, color=CATEGORY_COLOR[category], alpha=0.5, linewidths=0, label=CATEGORY_NAME[category], rasterized=True)
        top = kept[f"{mode}iou"].max() * 1.03
        ax.plot([0, top], [0, top], color=MUTED, lw=0.8)
        ax.set(xlabel="IoU expected from location alone (null)", ylabel="Observed IoU", xlim=(0, top), ylim=(0, top))
        ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), markerscale=2.5, fontsize=7, handletextpad=0.2)
        title(ax, f"a  {name}, last stage")
    counts = units.groupby(["model", "seed"])["area_category"].value_counts(normalize=True).groupby(["model", "area_category"]).mean().unstack(fill_value=0).reindex(r.models)
    left = np.zeros(len(counts))
    for category in ("concept", "location", "unaligned"):
        value = counts.get(category, pd.Series(0.0, counts.index)).to_numpy()
        axes[1].barh(range(len(counts)), value, left=left, height=0.65, color=CATEGORY_COLOR[category], edgecolor="white", linewidth=1.2)
        left += value
    axes[1].set(yticks=range(len(counts)), yticklabels=[MODEL_NAME[m] for m in counts.index], xlabel="Share of units", xlim=(0, 1))
    axes[1].invert_yaxis()
    title(axes[1], "b  Units per category")
    verdicts = moves.groupby("area_category")["motion_verdict"].value_counts(normalize=True).unstack(fill_value=0)
    labels, y = [], 0
    for category in ("concept", "location", "unaligned"):
        if category not in verdicts.index:
            continue
        left = 0
        for verdict, color in (("moves", BLUE), ("undecided", "#d9d9d9"), ("silent", "#f2f2f2"), ("stays", ORANGE)):
            value = verdicts.loc[category].get(verdict, 0)
            axes[2].barh(y, value, left=left, height=0.55, color=color, edgecolor="white", linewidth=1.2, label=verdict if y == 0 else None)
            if value > 0.08:
                axes[2].text(left + value / 2, y, f"{value:.0%}", ha="center", va="center", fontsize=7, color="white" if verdict in ("moves", "stays") else INK)
            left += value
        labels.append(f"{category}\n(n = {int((moves['area_category'] == category).sum())})")
        y += 1
    axes[2].set(yticks=range(y), yticklabels=labels, xlabel="Share of units, image shifted by 32 px", xlim=(0, 1))
    axes[2].invert_yaxis()
    axes[2].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7, handlelength=1, columnspacing=1)
    title(axes[2], "c  Does the map move with the image?")
    fig.suptitle(DATASET_NAME[r.dataset], x=0.01, ha="left", fontsize=10, color=MUTED)
    save(fig, out, f"F4_location_{r.dataset}")


def figure_thresholds(r, out):
    """F5: detectors and labels as the threshold changes."""
    counts = r.load("thresholds.csv")
    counts = counts[counts["last"] & counts["threshold"].str.startswith("q")].copy()
    labels = r.load("labels_by_threshold.csv")
    if not len(labels):
        return
    labels = labels[labels["last"]]
    counts = counts[counts["seed"].isin(labels["seed"].unique())]
    counts["q"] = counts["threshold"].str[1:].astype(float)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3), gridspec_kw={"wspace": 0.28})
    for column, color, name in (("naive_detectors", NEUTRAL, "IoU >= 0.04 (default recipe)"), ("n_concept_fdr", AQUA, "passes the null"), ("n_concept", BLUE, "passes the null and cIoU >= 0.02"), ("n_location", ORANGE, "IoU >= 0.04 but fails calibration")):
        share = (counts[column] / counts["n_units"]).groupby([counts["q"], counts["model"]]).mean().groupby("q").agg(["mean", "std"])
        axes[0].plot(share.index, share["mean"], color=color, lw=2, marker="o", ms=4, label=name)
    axes[0].axvline(0.005, color=MUTED, lw=0.8, ls=":")
    axes[0].text(0.0053, 1.0, "default", fontsize=7, color=MUTED)
    axes[0].set(xscale="log", xlabel="Quantile q (top fraction of activations)", ylabel="Share of units, mean over architectures", ylim=(0, 1.05))
    axes[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    title(axes[0], "a  Detectors at the last stage")
    quantiles = sorted(counts["q"].unique())
    shares = np.array([[(labels.loc[labels[f"q{q:g}_detector"].astype(str) == "True", f"q{q:g}_naive"].map(group_of) == group).mean() for q in quantiles] for group in GROUPS])
    shares = np.nan_to_num(shares)
    axes[1].stackplot(range(len(quantiles)), shares, colors=[GROUP_COLOR[g] for g in GROUPS], labels=GROUPS, edgecolor="white", linewidth=1.2)
    axes[1].set(xticks=range(len(quantiles)), xticklabels=[f"{q:g}" for q in quantiles], xlabel="Quantile q", ylabel="Share of default-recipe labels", ylim=(0, 1), xlim=(0, len(quantiles) - 1))
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7)
    title(axes[1], "b  Which structures the labels name")
    save(fig, out, f"F5_thresholds_{r.dataset}")


def figure_audit(r, out):
    """F6: oracle recovery against resolution, and the hierarchy tests."""
    audit = r.table("oracle_audit.csv")
    if not len(audit):
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 1.5], "wspace": 0.55})
    curve = audit[(audit["sigma"] == 0) & (audit["noise"] == 0.25)].groupby(["metric", "grid"])["recovered"].mean().unstack()
    shown = [("ciou_area", BLUE), ("iou_area", AQUA), ("pearson", MAGENTA), ("auc", ORANGE), ("iou", NEUTRAL)]
    for metric, color in shown:
        axes[0].plot(range(curve.shape[1]), curve.loc[metric], color=color, lw=2, marker="o", ms=4, label=METRIC_NAME[metric])
    axes[0].set(xticks=range(curve.shape[1]), xticklabels=[f"{g}x{g}" for g in curve.columns], xlabel="Layer grid", ylabel="Oracle units given the right label", ylim=(0, 1.02))
    axes[0].legend(fontsize=6.5, loc="lower right")
    title(axes[0], "a  Label recovery (noise 0.25 SD)")
    t3 = table_metrics(audit, pd.DataFrame())
    columns = {"recovery": "Recovery", "recovery_coarsest_grid": "Recovery\n6x6", "too_general_pass": "Child\nbeats parent", "too_general_pass_coarsest": "Child beats\nparent, 6x6", "too_specific_pass": "Parent\nbeats child", "too_specific_pass_coarsest": "Parent beats\nchild, 6x6"}
    grid = t3[list(columns)].to_numpy(dtype=float)
    axes[1].imshow(grid, cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
    for (i, j), value in np.ndenumerate(grid):
        axes[1].text(j, i, f"{value:.0%}", ha="center", va="center", fontsize=7, color="white" if value > 0.6 else INK)
    axes[1].set(xticks=range(len(columns)), xticklabels=columns.values(), yticks=range(len(t3)), yticklabels=[METRIC_NAME[m] for m in t3.index])
    axes[1].tick_params(length=0, labelsize=7)
    axes[1].grid(False)
    axes[1].spines[:].set_visible(False)
    title(axes[1], "b  Pass rates over all oracle corruptions")
    save(fig, out, f"F6_metric_audit_{r.dataset}")


def figure_single_combined(r, out):
    """F7: best single unit and best combination per structure and stage, with the segmentation ceiling."""
    probes = r.load("net2vec.csv")
    if not len(probes):
        return
    ceiling = r.table("ceiling.csv")
    fig, axes = plt.subplots(1, len(GROUPS), figsize=(12, 2.8), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, group in zip(axes, GROUPS):
        part = probes[probes["group"] == group]
        for column, color, name in (("single_ciou", NEUTRAL, "best single unit"), ("combined_ciou", BLUE, "best combination")):
            value = part.groupby(["model", "stage"])[column].mean().groupby("stage").agg(["mean", "min", "max"])
            ax.fill_between(value.index, value["min"], value["max"], color=color, alpha=0.18, lw=0)
            ax.plot(value.index, value["mean"], color=color, lw=2, marker="o", ms=4, label=name)
        if len(ceiling):
            ax.axhline(ceiling.loc[ceiling["group"] == group, "ceiling_ciou"].mean(), color=ORANGE, lw=1.4, ls="--", label="segmentation network")
        ax.set(xticks=range(1, 6), xlabel="Stage", ylim=(0, 1))
        title(ax, group)
    axes[0].set_ylabel("cIoU on held-out patients")
    axes[0].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0, 0.88))
    save(fig, out, f"F7_single_vs_combined_{r.dataset}")


def figure_layers(r, out):
    """F8: calibrated detectors per structure and stage for every architecture."""
    units = r.load("units.csv")
    units = units[units["area_category"] == "concept"].assign(group=lambda t: t["area_label"].map(group_of))
    size = r.index.groupby(["model", "stage"])["channels"].first()
    seeds = r.index.groupby("model")["seed"].nunique()
    fig, axes = plt.subplots(2, 5, figsize=(11.5, 4.3), sharey=True, gridspec_kw={"wspace": 0.1, "hspace": 0.5})
    for ax, model in zip(axes.flat, r.models):
        stages = r.index.loc[r.index["model"] == model, "stage"].unique()
        count = units[units["model"] == model].groupby(["stage", "group"]).size().unstack(fill_value=0).reindex(index=stages, columns=list(GROUPS), fill_value=0)
        share = count.div(size[model].reindex(stages), axis=0) / seeds[model]
        bottom = np.zeros(len(stages))
        for group in GROUPS:
            ax.bar(stages, share[group], bottom=bottom, width=0.7, color=GROUP_COLOR[group], edgecolor="white", linewidth=1, label=group)
            bottom += share[group].to_numpy()
        ax.set(xticks=stages)
        title(ax, MODEL_NAME[model])
    for ax in axes[:, 0]:
        ax.set_ylabel("Share of units")
    for ax in axes[-1]:
        ax.set_xlabel("Stage")
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.06), fontsize=7.5)
    save(fig, out, f"F8_layers_{r.dataset}")


def figure_ablation(r, out):
    """F9: effect of removing each structure's detectors per class, and what the most important units are labelled."""
    if not len(r.load("ablation.csv")):
        return
    t5 = table_ablation(r)
    classes = sorted(t5["class"].unique())
    groups = [g for g in GROUPS if g in set(t5["group"])]
    z = t5.pivot(index="group", columns="class", values="mean_z").reindex(index=groups, columns=classes)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.2), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.35})
    limit = max(2, np.nanmax(np.abs(z.to_numpy())))
    image = axes[0].imshow(z, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
    for (i, j), value in np.ndenumerate(z.to_numpy()):
        if np.isfinite(value):
            axes[0].text(j, i, f"{value:+.1f}", ha="center", va="center", fontsize=8, color="white" if abs(value) > 0.65 * limit else INK)
        if classes[j] in EXPECTED_LINKS[r.dataset].get(groups[i], ()):
            axes[0].add_patch(plt.Rectangle((j - 0.47, i - 0.46), 0.94, 0.92, fill=False, ec=INK, lw=1.4))
    axes[0].set(xticks=range(len(classes)), xticklabels=classes, yticks=range(len(groups)), yticklabels=groups, xlabel="Diagnosis (outlined: link a clinician would expect)")
    axes[0].grid(False)
    axes[0].spines[:].set_visible(False)
    fig.colorbar(image, ax=axes[0], fraction=0.04, pad=0.02).set_label("logit drop, z vs random sets", fontsize=7)
    title(axes[0], "a  Removing a structure's detectors")
    importance = r.load("importance.csv")
    top, everything = [], importance.assign(group=np.where(importance["category"] == "concept", importance["label"].fillna("").map(lambda x: group_of(x) if x else "none"), "not a detector"))
    for (_, _), part in everything.groupby(["model", "seed"]):
        for diagnosis in classes:
            top.append(part.nlargest(max(1, len(part) // 50), diagnosis)["group"].value_counts(normalize=True).rename(diagnosis))
    share = pd.concat(top, axis=1).fillna(0).T.groupby(level=0).mean().reindex(classes)
    left = np.zeros(len(classes))
    for group in (*GROUPS, "not a detector"):
        value = share.get(group, pd.Series(0.0, classes)).to_numpy()
        axes[1].barh(range(len(classes)), value, left=left, height=0.65, color=GROUP_COLOR.get(group, "#d9d9d9"), edgecolor="white", linewidth=1.2, label=group)
        left += value
    axes[1].set(yticks=range(len(classes)), yticklabels=classes, xlim=(0, 1), xlabel="Share of the top 2% most important units")
    axes[1].invert_yaxis()
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7)
    title(axes[1], "b  Labels of the units each class relies on")
    save(fig, out, f"F9_ablation_{r.dataset}")


def stability_summary(r):
    """Agreement of matched units between seeds (last stage)."""
    rows = []
    for path in sorted(r.folder.glob("*/matching_seed*.csv")):
        table = pd.read_csv(path, keep_default_na=False, na_values=["nan"])
        table = table[table["layer"] == table["layer"].iloc[-1]]
        good = table[table["r"] >= 0.5]
        both = good[(good["category"] == "concept") & (good["partner_category"] == "concept")]
        detectors = table[table["category"] == "concept"]
        expected = sum((both["label"].value_counts(normalize=True) * both["partner_label"].value_counts(normalize=True)).fillna(0)) if len(both) else np.nan
        rows.append({"model": path.parent.name, "pair": path.stem.removeprefix("matching_"), "units": len(table), "matched_r50": len(good), "median_r": table["r"].median(), "label_agreement": (both["label"] == both["partner_label"]).mean(), "label_agreement_chance": expected, "group_agreement": (both["label"].map(group_of) == both["partner_label"].map(group_of)).mean() if len(both) else np.nan, "detectors_with_same_partner": ((detectors["partner_category"] == "concept") & (detectors["label"] == detectors["partner_label"])).mean()})
    return pd.DataFrame(rows)


def write_report(root, alignment_path=None):
    """Write every table and figure of both datasets to ``<root>/paper``."""
    out = Path(root) / "paper"
    out.mkdir(parents=True, exist_ok=True)
    held = []
    for dataset in DATASET_NAME:
        folder = Path(root) / dataset
        if not (folder / "summary.csv").exists():
            continue
        r = Results(folder)
        r.table("concept_stats.csv").to_csv(out / f"T2_concepts_{dataset}.csv", index=False)
        if len(r.table("oracle_audit.csv")):
            table_metrics(r.table("oracle_audit.csv"), r.load("stability.csv")).to_csv(out / f"T3_metrics_{dataset}.csv")
        table_architectures(r).to_csv(out / f"T4_architectures_{dataset}.csv")
        if len(r.load("ablation.csv")):
            table_ablation(r).to_csv(out / f"T5_ablation_{dataset}.csv", index=False)
        if len(r.load("controls_ablation.csv")):
            table_ablation(r, "controls_ablation.csv").to_csv(out / f"T5b_ablation_within_diagnosis_{dataset}.csv", index=False)
        stability_summary(r).to_csv(out / f"seed_stability_{dataset}.csv", index=False)
        held.append(hypotheses(r, semcg_alignment(alignment_path) if dataset == "acdc" else None))
        for figure in (figure_location, figure_thresholds, figure_audit, figure_single_combined, figure_layers, figure_ablation):
            figure(r, out)
        print(f"[{dataset}] {len(r.index)} layers of {len(r.models)} architectures -> {out}")
    table = pd.concat(held, ignore_index=True)
    table.to_csv(out / "hypotheses.csv", index=False)
    return table
