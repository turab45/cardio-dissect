# CardioDissect

Location-calibrated network dissection of cardiac MRI classifiers: which heart structures do single units detect, once the fixed position of the heart is taken into account?

`semcg/` is a copy of the [SemCG](https://github.com/HXAI-MED/SemCG) package with additive changes (an M&Ms-2 short-axis dataset and `orig_shape` metadata). `dissect/` is new. Differences from the written protocol are listed in [docs/DEVIATIONS.md](docs/DEVIATIONS.md).

## Run

```bash
conda activate cinema
export CINEMA_RESULTS_ROOT="/media/kislay/New Volume/Turab/results/cinema_reproduction"
python run_dissect.py --dataset acdc --seeds 0 1 2            # every stage, all ten architectures
python run_dissect.py --dataset mnms2_sax --seeds 0 1 2
python make_dissect_figures.py dissect_outputs --images --semcg-alignment <SemCG acdc semantic_granularity_all.csv>
pytest tests/dissect -q                                       # tests marked "data" need CINEMA_RESULTS_ROOT
```

Finished outputs are skipped, so an interrupted run continues where it stopped; `--force` recomputes. Use `--models`, `--layers last|last2` and `--stages` for parts. Everything runs on the CPU (`--threads`), and `gcc` is needed once to compile `dissect/kernels.c`.

| Stage | Contribution | Output per layer (`dissect_outputs/<dataset>/<model>/seed_<s>/<layer>/`) |
| --- | --- | --- |
| `concepts` | C1 | `concepts_*.npz`, `concept_stats.csv` (T2), `orientation_check.png` in the dataset folder |
| `oracle` | C3 | `oracle_audit.csv`, `oracle_atlas.csv` in the dataset folder |
| `ceiling` | C4 | `ceiling.csv` in the dataset folder (downloads public CineMA segmentation weights) |
| `score` | C2, C3 | `units.csv`, `scores.npz`, `thresholds.csv`, `stability.csv`, `labels_by_threshold.csv` |
| `shift` | C2 | `shift.csv` |
| `net2vec`, `compose` | C4 | `net2vec.csv`, `compositions.csv` |
| `modulate`, `ablate` | C5 | `modulation.csv`, `ablation.csv`, `importance.csv` |
| `controls` | C2, C5 | `controls.csv` (motion test, null within diagnoses), `controls_ablation.csv`; last stage only |
| `match` | C5 | `<model>/matching_seed0_vs_seed<s>.csv` |

`make_dissect_figures.py` writes tables T2-T5, `hypotheses.csv` and figures F2-F9 to `dissect_outputs/paper/`.

`notebooks/cardiodissect_walkthrough.ipynb` shows every step and result, above all the concept bank. It reads `dissect_outputs/` and takes under a minute. The copy in `notebooks/` has no outputs; the executed copy and its HTML version are in `dissect_outputs/`, which is not committed because they show patient images.

`python -m dissect.levels --score`, then `python -m dissect.levels`, compares the levels of the concept bank (3, 6, 9, 18 and 39 concepts) and writes `paper/concept_levels*.csv`. Each unit's label is chosen on the fit cohort and scored on the report cohort, so a larger bank does not win by offering more labels.

## Reading `units.csv`

Columns without a prefix use the default threshold (top 0.5% of activations); columns with `area_` use one threshold per concept that matches the concept's mean area.

- `naive_label`, `naive_iou`, `naive_detector`: the Network Dissection recipe (best IoU, cut-off 0.04).
- `category`: `concept` (q < 0.05 against other patients' masks and cIoU >= 0.02), `location` (passes the recipe, fails calibration), `unaligned`, or `degenerate` (mask covers more than half the image, or nothing). `category_fdr` drops the cIoU margin.
- `label`, `iou`, `null_iou`, `ciou`, `p`, `q`: the calibrated label and its test.
- `sci`: how similar the unit's map is to its mean map (1 = fires at the same place in every image).

`location` means that position alone *explains* the overlap. Whether the unit has a fixed position is answered by `controls.csv`: when the image is translated, the map of a unit that `moves` goes with the image content (not necessarily the heart), the map of a unit that `stays` does not. The `within_*` columns repeat the calibration with masks shuffled only among patients with the same diagnosis.

## Code map

`geometry.py`, `concept_bank.py` (43 concepts) · `layers.py` (stages per architecture) · `kernels.c`, `native.py` (bit-packed counts and exact permutation null) · `scores.py` (dense reference for the kernels, AUPRC) · `thresholds.py` · `calibration.py` (BH, categories) · `scoring.py` · `shift.py` · `controls.py` · `oracle.py` · `net2vec.py` · `compositional.py` · `modulation.py` · `ablation.py` · `matching.py` · `ceiling.py` · `pipeline.py` · `reporting.py`, `gallery.py`.

## GPU note

On this workstation the RTX 4090 logged `Xid 109 CTX SWITCH TIMEOUT` on 3 Nov 2026 and has reported "System is not in ready state" since; a single matrix product did not finish in 200 s. A reboot should clear it.
