"""How much does each level of the concept bank add? Anatomy (3), + phase (6), + AHA segments (9 and 18), full bank (39).

A larger bank always offers a better best label, so every unit's label is chosen on the fit cohort and scored on the report cohort.
Phase-free concepts are the union of a structure's ED and ES masks. They are scored here (last stage only); all others come from ``scores.npz``.

    python -m dissect.levels --score --datasets acdc mnms2_sax     # phase-free scores -> levels.npz in the layer folders
    python -m dissect.levels                                       # tables -> dissect_outputs/paper/concept_levels*.csv
"""

import argparse
import os

ANATOMY, AHA = ("LV", "MYO", "RV"), tuple(f"AHA{i}" for i in range(7, 13))
FREE = (*ANATOMY, *AHA)
CHECK = "MYO_ED"  # scored again with the phase-free concepts and compared with scores.npz


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--datasets", nargs="+", default=["acdc", "mnms2_sax"])
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--output", default="dissect_outputs")
    return parser.parse_args()


def score_phase_free(args):
    """Area-matched cIoU and permutation p-value of every last-stage unit for the nine phase-free concepts."""
    import time

    import numpy as np
    import torch

    from semcg.models import load_classifier

    from .concept_bank import INDEX
    from .config import DissectConfig
    from .data import load_cohorts
    from .layers import extract_layers
    from .native import PackedMasks, permutation_indices
    from .reporting import Results
    from .scores import chance_corrected
    from .scoring import area_bits
    from .thresholds import area_matched

    def union(cohort, cfg):
        masks = cohort.bank.masks
        free = [masks[:, INDEX[f"{name}_ED"]] | masks[:, INDEX[f"{name}_ES"]] for name in FREE]
        return PackedMasks(np.stack([*free, masks[:, INDEX[CHECK]]], 1), cohort.valid, cfg.border_band_px)

    for dataset in args.datasets:
        cfg = DissectConfig(dataset=dataset, output_root=args.output)
        fit_cohort, report_cohort = load_cohorts(cfg)
        fit, report = union(fit_cohort, cfg), union(report_cohort, cfg)
        perms = permutation_indices(report_cohort.strata, cfg.n_permutations, cfg.permutation_seed)
        fractions = np.maximum(fit.area / fit.n_valid, 1e-6)
        index = Results(cfg.output_dir).index
        index = index[index["last"] & index["seed"].isin(args.seeds) & (index["model"].isin(args.models) if args.models else True)]
        for row in index.itertuples():
            if (row.path / "levels.npz").exists():
                continue
            start = time.perf_counter()
            model = load_classifier(row.model, cfg.replace(model_seed=row.seed).semcg)
            maps = [extract_layers(model, cohort.images, [row.layer], torch.device("cpu"))[row.layer] for cohort in (fit_cohort, report_cohort)]
            parts = {"fit_ciou": [], "ciou": [], "p": []}
            for units in np.array_split(np.arange(maps[0].shape[1]), -(-maps[0].shape[1] // cfg.unit_chunk)):
                values = fit.upsample(maps[0][:, units])
                limits = area_matched(values[:, :, ::2, ::2], float(fit.valid[:, ::2, ::2].sum()), fractions).numpy()
                observed, expected = fit.matched(area_bits(values.numpy(), limits, cfg.strict_threshold), paired=True)
                test = report.area_test(area_bits(report.upsample(maps[1][:, units]).numpy(), limits, cfg.strict_threshold), perms)
                for key, value in (("fit_ciou", chance_corrected(torch.from_numpy(observed), torch.from_numpy(expected)).numpy()), ("ciou", test["corrected"]), ("p", test["p"])):
                    parts[key].append(value)
            parts = {key: np.concatenate(value).astype(np.float32) for key, value in parts.items()}
            with np.load(row.path / "scores.npz") as saved:
                for ours, theirs in (("fit_ciou", "array__fit_ciou_area"), ("ciou", "area__corrected"), ("p", "area__p")):
                    np.testing.assert_allclose(parts[ours][:, -1], saved[theirs][:, INDEX[CHECK]], atol=2e-3, err_msg=f"{row.path} {ours}")
            np.savez_compressed(row.path / f"levels.{os.getpid()}.npz", names=np.array(FREE), **{key: value[:, :-1] for key, value in parts.items()})
            os.replace(row.path / f"levels.{os.getpid()}.npz", row.path / "levels.npz")  # never leaves a half-written file behind
            print(f"[{dataset}/{row.model}/seed {row.seed}] {len(parts['p'])} units in {time.perf_counter() - start:.0f}s", flush=True)


def level_columns():
    from .concept_bank import LABEL_CONCEPTS, PHASES

    anatomy, segments = [f"{n}_{p}" for p in PHASES for n in ANATOMY], [f"{n}_{p}" for p in PHASES for n in AHA]
    return {"anatomy (3)": list(ANATOMY), "anatomy + AHA (9)": list(FREE), "anatomy x phase (6)": anatomy, "anatomy x phase + AHA (18)": anatomy + segments, "full bank (39)": list(LABEL_CONCEPTS)}


def unit_labels(args):
    """One row per unit and level: the label chosen on the fit cohort and its score on the report cohort."""
    import numpy as np
    import pandas as pd

    from .calibration import benjamini_hochberg
    from .concept_bank import CONCEPTS
    from .config import DissectConfig
    from .reporting import Results

    frames = []
    for dataset in args.datasets:
        cfg = DissectConfig(dataset=dataset, output_root=args.output)
        for row in Results(cfg.output_dir).index.itertuples():
            with np.load(row.path / "scores.npz") as saved:
                names, fit_ciou, ciou, p = list(CONCEPTS), saved["array__fit_ciou_area"], saved["area__corrected"], saved["area__p"]
            if (row.path / "levels.npz").exists():
                with np.load(row.path / "levels.npz") as free:
                    names = names + list(free["names"])
                    fit_ciou, ciou, p = (np.concatenate([a, free[key]], 1) for a, key in ((fit_ciou, "fit_ciou"), (ciou, "ciou"), (p, "p")))
            usable = (pd.read_csv(row.path / "units.csv", usecols=["area_category"])["area_category"] != "degenerate").to_numpy()
            for level, wanted in level_columns().items():
                if not set(wanted) <= set(names):
                    continue
                columns = np.array([names.index(name) for name in wanted])
                rows = np.arange(len(p))
                pick = columns[np.nan_to_num(fit_ciou[:, columns], nan=-np.inf).argmax(1)]
                score, q = ciou[rows, pick], np.ones(len(p))
                q[usable] = benjamini_hochberg(p[rows, pick][usable])
                frames.append(pd.DataFrame({"dataset": dataset, "model": row.model, "seed": row.seed, "stage": row.stage, "grid": row.grid, "last": row.last, "unit": rows, "level": level, "label": np.array(names)[pick], "ciou": score, "detector": usable & (q < cfg.fdr_q) & (score >= cfg.ciou_margin)}))
    return pd.concat(frames, ignore_index=True)


def write_tables(args):
    from pathlib import Path

    import pandas as pd

    units = unit_labels(args)
    out = Path(args.output) / "paper"
    keys = ["dataset", "level"]
    last = units[units["last"]]
    per_model = last.groupby([*keys, "model"], sort=False).agg(units=("unit", "size"), detectors=("detector", "mean"), ciou=("ciou", "mean")).reset_index()
    table = per_model.groupby(keys, sort=False).agg(models=("model", "nunique"), detector_share=("detectors", "mean"), detector_share_sd=("detectors", "std"), heldout_ciou=("ciou", "mean")).reset_index()
    table["labels_in_use"] = [last[(last["dataset"] == r.dataset) & (last["level"] == r.level) & last["detector"]]["label"].nunique() for r in table.itertuples()]
    table.to_csv(out / "concept_levels.csv", index=False)

    # Units whose label changes when a level is added: is the new label better on patients it was not chosen on?
    steps = [("anatomy (3)", "anatomy + AHA (9)"), ("anatomy (3)", "anatomy x phase (6)"), ("anatomy x phase (6)", "anatomy x phase + AHA (18)"), ("anatomy x phase + AHA (18)", "full bank (39)")]
    wide = units.set_index(["dataset", "model", "seed", "stage", "grid", "last", "unit", "level"])[["label", "ciou", "detector"]].unstack("level")
    rows = []
    for old, new in steps:
        pair = wide[[("label", old), ("label", new), ("ciou", old), ("ciou", new), ("detector", old), ("detector", new)]].dropna()
        pair.columns = ["old", "new", "ciou_old", "ciou_new", "det_old", "det_new"]
        pair = pair.reset_index()
        pair["changed"] = pair["old"] != pair["new"]
        for (dataset, grid), part in pair.groupby(["dataset", "grid"], sort=False):
            moved = part[part["changed"]]
            gain = (moved["ciou_new"] - moved["ciou_old"]).groupby(moved["model"]).mean()
            rows.append({"dataset": dataset, "step": f"{old} -> {new}", "grid": grid, "units": len(part), "changed": part["changed"].mean(), "ciou_before": moved["ciou_old"].mean(), "ciou_after": moved["ciou_new"].mean(), "models_better": int((gain > 0).sum()), "models": len(gain), "detectors_before": part["det_old"].astype(bool).mean(), "detectors_after": part["det_new"].astype(bool).mean()})
    steps = pd.DataFrame(rows).sort_values(["dataset", "step", "grid"])
    steps.to_csv(out / "concept_levels_steps.csv", index=False)
    labels = last[last["detector"]].groupby([*keys, "label"]).size().rename("units").reset_index()
    labels.to_csv(out / "concept_levels_labels.csv", index=False)
    return table, steps, labels


if __name__ == "__main__":
    arguments = parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(arguments.threads), MKL_NUM_THREADS=str(arguments.threads), OMP_WAIT_POLICY="PASSIVE", GOMP_SPINCOUNT="0", KMP_BLOCKTIME="0")
    if arguments.score:
        score_phase_free(arguments)
    else:
        for result in write_tables(arguments):
            print(result.round(4).to_string())
