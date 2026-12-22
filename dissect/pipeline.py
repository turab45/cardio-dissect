"""Run the dissection stages of one model and write their tables."""

import json
import time

import numpy as np
import pandas as pd
import torch

from semcg.models import load_classifier

from .ablation import ablate_layer, unit_importance
from .compositional import compose_layer
from .concept_bank import CONCEPTS, INDEX
from .config import write_config
from .controls import control_table
from .layers import extract_layers, resolve_stages
from .matching import match_table
from .modulation import modulate_layer
from .net2vec import probe_layer
from .scoring import LayerScores, bootstrap_ciou, score_units, stability_table, sweep_table, unit_table
from .shift import shift_test

LAYER_STAGES = ("score", "shift", "net2vec", "compose", "modulate", "ablate", "controls")
LAST_ONLY = ("ablate", "controls")
OUTPUTS = {"score": "units.csv", "shift": "shift.csv", "net2vec": "net2vec.csv", "compose": "compositions.csv", "modulate": "modulation.csv", "ablate": "ablation.csv", "controls": "controls_ablation.csv"}
CPU = torch.device("cpu")


def save_scores(scores, q, folder):
    tests = {f"{name}__{key}": value.astype(np.float32) for name, test in scores.tests.items() for key, value in test.items() if key != "null_sd" or name in ("base", "area")}
    np.savez_compressed(folder / "scores.npz", concepts=np.array(CONCEPTS), **tests, **{f"active__{name}": value.astype(np.float32) for name, value in scores.active.items()}, **{f"q_bh__{name}": value.astype(np.float32) for name, value in q.items()}, **{f"array__{name}": value.astype(np.float32) for name, value in scores.arrays.items()})


def load_scores(folder):
    with np.load(folder / "scores.npz") as data:
        tests, arrays, active = {}, {}, {}
        for key in data.files:
            kind, _, name = key.partition("__")
            if kind == "array":
                arrays[name] = data[key]
            elif kind == "active":
                active[name] = data[key]
            elif kind not in ("concepts", "q_bh"):
                tests.setdefault(kind, {})[name] = data[key]
    return LayerScores(tests, arrays, active)


def label_thresholds(units, scores, cfg):
    """Concept index and threshold of every unit in the default and in the area-matched mode."""
    base = np.array([INDEX[name] for name in units["naive_label"]])
    area = np.array([INDEX[label if isinstance(label, str) and label else naive] for label, naive in zip(units["area_label"], units["area_naive_label"])])
    rows = np.arange(len(units))
    return (base, scores.arrays["quantiles"][:, cfg.quantile_grid.index(cfg.alpha)]), (area, scores.arrays["area_thresholds"][rows, area])


def read_units(folder):
    return pd.read_csv(folder / "units.csv", keep_default_na=False, na_values=["nan", "NaN"])


def run_model(ctx, tag, cfg, stages, formulas=None, layers="all", full=True, force=False):
    """Run ``stages`` for every selected layer. ``full`` adds the threshold sweep and the AUC/AUPRC/boundary metrics."""
    started = time.time()
    model = load_classifier(tag, cfg.semcg)
    shapes = resolve_stages(tag, model, ctx.report_cohort.images[:1], CPU)
    names = list(shapes) if layers == "all" else list(shapes)[-1:] if layers == "last" else list(shapes)[-2:]
    pending = {name: [stage for stage in LAYER_STAGES if stage in stages and (force or not (cfg.layer_dir(tag, name) / OUTPUTS[stage]).exists())] for name in names}
    pending = {name: [stage for stage in todo if stage not in LAST_ONLY or name == list(shapes)[-1]] for name, todo in pending.items()}
    if not any(pending.values()):
        return
    needed = [name for name, todo in pending.items() if todo]
    fit_all, report_all = (extract_layers(model, cohort.images, needed, CPU) for cohort in (ctx.fit_cohort, ctx.report_cohort))
    for name in needed:
        todo, folder, begin = pending[name], cfg.layer_dir(tag, name), time.time()
        fit_maps, report_maps = fit_all.pop(name), report_all.pop(name)
        # config.json keeps the code version of the scores; stages that are added later get their own record
        write_config(cfg, folder, "config.json" if "score" in todo else f"config_{todo[0]}.json", model=tag, layer=name, layer_shape=shapes[name], full=full)
        if "score" in todo:
            scores = score_units(ctx, fit_maps, report_maps, sweep=full, metrics=full)
            units, q = unit_table(scores, fit_maps, report_maps, cfg)
            (base_concept, base_limit), (area_concept, area_limit) = label_thresholds(units, scores, cfg)
            for mode, concept, limit in (("", base_concept, base_limit), ("area_", area_concept, area_limit)):
                chosen = np.nonzero(units[f"{mode}category"] == "concept")[0]
                interval = np.full((len(units), 2), np.nan)
                # the interval belongs to the calibrated label, which can differ from the default label in base mode
                label = np.array([INDEX[units[f"{mode}label"][unit]] for unit in chosen], dtype=int)
                interval[chosen] = bootstrap_ciou(ctx, report_maps, limit[chosen], chosen, label)
                units[f"{mode}ciou_lo"], units[f"{mode}ciou_hi"] = interval.T
            counts, labels = sweep_table(scores, cfg)
            counts.to_csv(folder / "thresholds.csv", index=False)
            if full:
                stability_table(labels, cfg).to_csv(folder / "stability.csv", index=False)
                pd.DataFrame({f"{key}_{field}": value[column] for key, value in labels.items() for field, column in (("naive", "naive_label"), ("detector", "naive_detector"), ("calibrated", "label"))}).to_csv(folder / "labels_by_threshold.csv", index_label="unit")
            save_scores(scores, q, folder)
            units.to_csv(folder / "units.csv", index=False)
        scores, units = load_scores(folder), read_units(folder)
        (base_concept, base_limit), (area_concept, area_limit) = label_thresholds(units, scores, cfg)
        detectors = np.nonzero(units["area_category"] == "concept")[0]
        if "shift" in todo:
            extract = lambda images, name=name: extract_layers(model, images, [name], CPU)[name]
            base, area = (shift_test(ctx, extract, limit, concept) for concept, limit in ((base_concept, base_limit), (area_concept, area_limit)))
            pd.DataFrame({"unit": units["unit"], "category": units["category"], "naive_detector": units["naive_detector"], "area_category": units["area_category"], **base, **{f"area_{key}": value for key, value in area.items()}}).to_csv(folder / "shift.csv", index=False)
        if "net2vec" in todo:
            probe_layer(ctx, fit_maps, report_maps, scores).to_csv(folder / "net2vec.csv", index=False)
        if "compose" in todo:
            compose_layer(ctx, formulas(), fit_maps, report_maps, scores, np.nonzero(units["category"] != "degenerate")[0]).to_csv(folder / "compositions.csv", index=False)
        if "modulate" in todo:
            modulate_layer(ctx, report_maps, area_limit[detectors], detectors, area_concept[detectors]).to_csv(folder / "modulation.csv", index=False)
        if "ablate" in todo:
            ablate_layer(ctx, model, name, fit_maps, report_maps, units["area_label"].to_numpy(), units["area_category"].to_numpy()).to_csv(folder / "ablation.csv", index=False)
            importance = unit_importance(ctx, model, name, fit_maps, report_maps)
            pd.DataFrame(importance, columns=ctx.report_cohort.classes).assign(label=units["area_label"], category=units["area_category"]).to_csv(folder / "importance.csv", index_label="unit")
        if "controls" in todo:
            extract = lambda images, name=name: extract_layers(model, images, [name], CPU)[name]
            table = control_table(ctx, extract, report_maps, scores)
            table.to_csv(folder / "controls.csv", index=False)
            ablate_layer(ctx, model, name, fit_maps, report_maps, table["within_area_label"].fillna("").to_numpy(), table["within_area_category"].to_numpy()).to_csv(folder / "controls_ablation.csv", index=False)
        print(f"[{cfg.dataset}/{tag}/seed {cfg.model_seed}] {name} {shapes[name]}: {', '.join(todo)} in {time.time() - begin:.0f}s", flush=True)
    print(f"[{cfg.dataset}/{tag}/seed {cfg.model_seed}] done in {time.time() - started:.0f}s", flush=True)


def match_seeds(ctx, tag, cfg, seeds, force=False):
    """Match the units of the first seed to those of the other seeds in every layer that has unit tables."""
    first, *others = seeds
    folder = cfg.output_dir / tag
    others = [seed for seed in others if force or not (folder / f"matching_seed{first}_vs_seed{seed}.csv").exists()]
    if not others:
        return
    maps = {}
    for seed in (first, *others):
        model = load_classifier(tag, cfg.replace(model_seed=seed).semcg)
        names = list(resolve_stages(tag, model, ctx.report_cohort.images[:1], CPU))
        maps[seed] = extract_layers(model, ctx.report_cohort.images, names, CPU)
    for seed in others:
        tables = []
        for name in names:
            units = [read_units(cfg.replace(model_seed=s).layer_dir(tag, name)) for s in (first, seed)]
            tables.append(match_table(maps[first][name], maps[seed][name], *units).assign(layer=name))
        pd.concat(tables).to_csv(folder / f"matching_seed{first}_vs_seed{seed}.csv", index=False)
    print(f"[{cfg.dataset}/{tag}] matched seed {first} to {others}", flush=True)


def summarise(cfg):
    """``summary.csv``: one row per dissected layer."""
    rows = []
    for path in sorted(cfg.output_dir.glob("*/seed_*/*/units.csv")):
        folder = path.parent
        units, config = read_units(folder), json.loads((folder / "config.json").read_text())
        row = {"model": config["model"], "seed": config["model_seed"], "layer": config["layer"], "channels": config["layer_shape"][0], "grid": config["layer_shape"][1]}
        for mode in ("", "area_"):
            category = units[f"{mode}category"]
            row |= {f"{mode}naive_detectors": int(units[f"{mode}naive_detector"].sum()), **{f"{mode}{name}": int((category == name).sum()) for name in ("concept", "location", "unaligned", "degenerate")}, f"{mode}concept_fdr": int((units[f"{mode}category_fdr"] == "concept").sum()), f"{mode}unique_concepts": int(units.loc[category == "concept", f"{mode}label"].nunique())}
        if (folder / "shift.csv").exists():
            shift = pd.read_csv(folder / "shift.csv")
            for mode in ("", "area_"):
                failed = shift[shift[f"{mode}category"] == "location"]
                row |= {f"{mode}location_follows": int((failed[f"{mode}shift_verdict"] == "follows").sum()), f"{mode}location_stays": int((failed[f"{mode}shift_verdict"] == "stays").sum())}
        metrics = cfg.semcg.model_root / config["model"] / "stacked" / "imagenet" / f"seed_{config['model_seed']}" / "test" / "metrics.json"
        row["test_auc"] = json.loads(metrics.read_text())["roc_auc"] if metrics.exists() else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(cfg.output_dir / "summary.csv", index=False)
    return table
