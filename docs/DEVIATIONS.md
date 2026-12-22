# Where the code differs from the written protocol, and why

The protocol is the "Implementation guide" of the paper outline (19 Dec 2026).

## Facts in the guide that did not match the data

| Guide | Found | Consequence |
| --- | --- | --- |
| I.2: ACDC images are "not cropped around the heart" | CineMA preprocessing crops every image to 192 x 192 **around the ground-truth ED LV mask** (`cinema/data/acdc/preprocess.py`, same for M&Ms-2). The LV centroid varies by only about 3 px (SD). | The location confound is built into the input by preprocessing. It has to be stated in the paper, and it makes the permutation null conservative (see the shift test). |
| I.6: rows point down, RV on the image left | Arrays are stored as (x, y). ACDC needs a transpose to reach standard display; M&Ms-2 is already in display order. | `DISPLAY_TRANSPOSE` in `dissect/config.py`. Without it AHA and insertion labels would be wrong in ACDC. |
| I.12 Q3: some patients may be flipped | None of the viewed patients is. M&Ms-2 headers have inverted x and y directions, so headers must not be used for orientation. | No patient is flipped or dropped. |
| 4.4: grids 7, 14, 28, 56 | Inputs are 192 px, so the layer grids are 6, 12, 24, 48. | `oracle_grids` changed. |
| I.2: the last `feature_layer_candidates` entry is the v2 layer | Checkpoints end at `denseblock4` and `features.7`, before `norm5` and `features.8`. | Both layers are dissected; the last stage is `norm5` / `features.8`. |
| MobileNetV3-S checkpoint lists `features.2, 4, 9, 12` | The guide's rule (last block before each stride change) gives 1, 3, 8, 12. | The guide's rule is used; the last (SemCG) layer is the same. |
| M&Ms-2 SAX `DatasetSpec` | Checkpoint family is `mnms2_sax_mid_2d_architecture_bank`. | Dataset key `mnms2_sax`, data folder still `mnms2`. |

## Changes to the method

| Change | Reason |
| --- | --- |
| **Motion test added** (`dissect/controls.py`, last stage) | Failing the permutation null does not show that a unit has a fixed position. With LV-centred crops and a 6 x 6 grid, a unit that sees the heart can fail because the heart is always in the same place. The images are translated by 32 px (one grid cell) and each unit's map is compared with its own old map: it moves with the image or it stays. Units that fail the null are called *location-explainable*, not "location detectors". A unit that moves responds to image content; that content need not be the heart, and convolutional layers are expected to move by construction. |
| Concept shift test (`dissect/shift.py`) | Earlier version of the same idea that compares a unit with its concept. Its verdict "stays" also covers units that track tissue beside the heart, so it is not evidence for a fixed position. Kept in `shift.csv`, not used in the report. |
| **Null within diagnoses added** (`dissect/controls.py`, last stage) | A centred blob that fires only in patients with large ventricles beats the ordinary null for "LV" without localising anything. Pairing images only with masks of patients with the same diagnosis (and vendor) removes this. The ablation of H7 is repeated with the labels that survive (`controls_ablation.csv`). |
| Perfect-unit baseline for H6 (`perfect_unit_modulation.csv`) | Large structures are easier to hit on a 6 x 6 grid, so even a perfect unit aligns better in some diagnoses. |
| H4 is reported separately for 6 x 6 grids | There a perfect MYO or border unit reaches a cIoU of only about 0.02 to 0.03 on average, so the hypothesis cannot be tested. The ratio is a ratio of means per architecture, because single values close to 0 make a ratio per concept meaningless. |
| 10,000 permutations (was 1000) | Benjamini-Hochberg over about 20,000 pairs cannot reject anything at p >= 0.001 unless 2% of all pairs reach that floor. |
| 10,000 random sets in ablation (was 1000) | Holm over concept x class has the same problem. |
| `A > T` instead of `>=` outside test T1 | With `>=`, a ReLU unit whose threshold is 0 is "active" in every pixel and gets a high IoU. T1 still checks exact agreement with SemCG's `>=`. Units that cover more than half the image, or nothing, are reported as `degenerate`. |
| Area-matched quantiles are taken after upsampling | Bilinear upsampling lowers peaks, so a quantile of the layer grid does not give the intended area. |
| C4 (probes) and C5 use area-matched labels | With q = 0.005 hardly any last-stage unit is a calibrated detector, so there is nothing to modulate or ablate. Compositions keep the default threshold. |
| Probes use FISTA instead of Adam | The L1 path needs exact zeros to count units. Penalty and threshold are chosen on held-out *training* patients, and single units and combinations are scored by the same rule. |
| Compositions are searched exhaustively | Cheap with pixel patterns, and it contains every beam-search result. Formulas are chosen on fit patients and tested on report patients. |
| Ablation only at the last stage | Everything after it is pooling and a linear head, so 10,000 random sets are exact and cheap. Earlier stages would need about 20 minutes per model and set size. |
| Controls (ring, background) are never labels | They are scored, but a unit is not named after a control. |
| No activation cache; CPU kernels | Extraction takes seconds. The GPU of the workstation was unusable (Xid 109, see README), so counting was rewritten with bit-packed masks (`kernels.c`), checked against a dense reference. |
| Sweep, AUC/AUPRC/boundary, probes and compositions on seed 0 only | Compute. Calibration, shift test, modulation, ablation and matching run on all three seeds. |
| No permutation p-value for AUPRC | It is not a sum over pixels, so the exact null is not available at this cost. |

## What the controls showed (last stage, both datasets)

- No default-recipe detector that fails calibration has a fixed position (0 of 3778 on ACDC, 0 of 3043 on M&Ms-2). Call these units "explainable by location", not "location detectors". The test does return `stays` for other units, mostly in EfficientNet-B3 and DenseNet-161.
- 63% (ACDC) and 59% (M&Ms-2) of the area-matched detectors survive the null within diagnoses.
- H7 on ACDC weakens from 4/4 to 1/4 links (LV to DCM) with the surviving labels. These sets are smaller, so part of the drop can be lost power. M&Ms-2 has 0/5 links with either labelling.
- H6 at group level is confounded by structure size: a perfect MYO unit is best in HCM for 67% of its concepts on ACDC (detectors: 63%), and a perfect LV unit is best in the LV class for 60% on M&Ms-2 (detectors: 30%). The other two cases exceed the baseline (MYO on M&Ms-2, 63% vs 33%; LV on ACDC, 39% vs 20%), but no formal test was run.

## Still open

- `EXPECTED_LINKS` in `dissect/config.py` (H7) needs a cardiologist's confirmation.
- The orientation overlays were checked by Claude; the protocol asks for a human check.
- `compare_outputs.py` was run on 2026-12-20 for MobileNetV3-Small and ResNet-34 on ACDC, on CPU, original `semcg/` against the vendored copy: 14 output files compared, 0 with differences (run time is ignored). All 450 data items of both datasets were also identical. The other eight architectures, and SemCG outputs on M&Ms-2, were not compared.
- The ACDC report cohort has 60 patients (12 per class), so the modulation test has little power.
- CineMA's segmentation checkpoint may have seen the 10 ACDC validation patients during its own training, so the ceiling is slightly optimistic.
