"""Location-calibrated dissection of the cardiac MRI classifiers. See README.md for the stages and outputs."""

import argparse
import os
import traceback

STAGES = ("concepts", "oracle", "ceiling", "score", "shift", "net2vec", "compose", "modulate", "ablate", "controls", "match")
ALIASES = {"baseline": "score", "calibrate": "score", "sweep": "score"}  # one pass over the pixels computes all three


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("acdc", "mnms2_sax"), default="acdc")
    parser.add_argument("--models", nargs="+", default=["all"])
    parser.add_argument("--seeds", nargs="*", type=int, default=[0])
    parser.add_argument("--layers", choices=("all", "last", "last2"), default="all")
    parser.add_argument("--stages", nargs="+", choices=(*STAGES, *ALIASES, "all"), default=["all"])
    parser.add_argument("--full-seeds", nargs="*", type=int, default=[0], help="Seeds that also get the threshold sweep, AUC/AUPRC/boundary scores, probes and compositions.")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--output", default="dissect_outputs")
    parser.add_argument("--force", action="store_true", help="Recompute outputs that already exist.")
    return parser.parse_args()


def main():
    args = parse_args()
    # Everything runs on the CPU; set before torch starts its thread pools.
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
    # torch and the C kernels bring separate OpenMP runtimes; idle threads must sleep instead of spinning
    os.environ.update(OMP_WAIT_POLICY="PASSIVE", GOMP_SPINCOUNT="0", KMP_BLOCKTIME="0")
    from functools import lru_cache

    from dissect.compositional import FormulaBank
    from dissect.concept_stage import run_concepts
    from dissect.config import DissectConfig
    from dissect.data import load_cohorts
    from dissect.pipeline import match_seeds, run_model, summarise
    from dissect.scoring import Context

    stages = set(STAGES) if "all" in args.stages else {ALIASES.get(stage, stage) for stage in args.stages}
    cfg = DissectConfig(dataset=args.dataset, output_root=args.output)
    models = cfg.semcg.spec.architectures if "all" in args.models else args.models
    fit, report = load_cohorts(cfg)
    out = cfg.output_dir
    if "concepts" in stages and (args.force or not (out / "concept_stats.csv").exists()):
        run_concepts(fit, report, cfg)
    ctx = Context(fit, report, cfg)
    if "oracle" in stages and (args.force or not (out / "oracle_audit.csv").exists()):
        from dissect.oracle import run_oracle

        audit, atlas = run_oracle(ctx)
        atlas.to_csv(out / "oracle_atlas.csv", index=False)
        audit.to_csv(out / "oracle_audit.csv", index=False)
    if "ceiling" in stages and (args.force or not (out / "ceiling.csv").exists()):
        from dissect.ceiling import run_ceiling

        run_ceiling(ctx)[0].to_csv(out / "ceiling.csv", index=False)
    if "controls" in stages and (args.force or not (out / "perfect_unit_modulation.csv").exists()):
        from dissect.controls import perfect_unit_modulation

        perfect_unit_modulation(ctx).to_csv(out / "perfect_unit_modulation.csv", index=False)
    formulas = lru_cache(None)(lambda: FormulaBank(ctx))
    failures = []
    for seed in args.seeds:
        full = seed in args.full_seeds
        active = stages if full else stages - {"net2vec", "compose"}
        for tag in models:
            try:
                run_model(ctx, tag, cfg.replace(model_seed=seed), active, formulas, args.layers, full, args.force)
            except Exception:
                failures.append((tag, seed))
                print(f"[{tag}/seed {seed}] FAILED\n{traceback.format_exc()}", flush=True)
    if "match" in stages and len(args.seeds) > 1:
        for tag in models:
            if not any(tag == failed for failed, _ in failures):
                match_seeds(ctx, tag, cfg, args.seeds, args.force)
    if any(out.glob("*/seed_*/*/units.csv")):
        summarise(cfg)
    print(f"Finished {args.dataset}; failures: {failures or 'none'}", flush=True)
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
