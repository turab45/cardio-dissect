"""Controls: units that move or stay, and a unit that detects the diagnosis instead of the structure."""

from types import SimpleNamespace

import numpy as np
import torch
from hearts import pair

from dissect.concept_bank import INDEX, ConceptBank
from dissect.config import DissectConfig
from dissect.controls import control_table, diagnosis_strata, motion_test, perfect_unit_modulation
from dissect.scoring import Context, score_units, unit_table
from dissect.shift import directions, translate

CFG = DissectConfig(dataset="mnms2_sax", n_permutations=2000, n_label_permutations=100, auc_bins=256, shift_px=32)


def cohort(n, seed):
    """Class B has large ventricles; the position varies a little in both classes."""
    rng = np.random.default_rng(seed)
    labels = np.arange(n) % 2
    segments = np.stack([np.stack(pair(center=(48 + rng.integers(-4, 5), 52 + rng.integers(-4, 5)), lv=int(rng.integers(16, 19) if y else rng.integers(7, 10)))) for y in labels])
    valid = np.ones((n, 96, 96), dtype=bool)
    bank = ConceptBank.from_segments(segments, valid, CFG)
    return SimpleNamespace(bank=bank, valid=valid, strata=np.zeros(n, int), labels=labels, classes=("A", "B"), images=torch.from_numpy(bank.masks[:, [INDEX["LV_ED"], INDEX["RV_ED"]]]).float())


def blob(n, amplitude):
    y, x = torch.meshgrid(torch.arange(24.0), torch.arange(24.0), indexing="ij")
    return torch.exp(-((y - 12) ** 2 + (x - 13) ** 2) / 30)[None].repeat(n, 1, 1) * torch.as_tensor(amplitude, dtype=torch.float32)[:, None, None]


def extract(images):
    """Unit 0 sees the LV, unit 1 is a fixed blob that only fires in patients with a large LV."""
    content = torch.nn.functional.adaptive_avg_pool2d(images[:, :1], 24)[:, 0]
    large = (images[:, 0].sum((1, 2)) > 500).float()
    return torch.stack([content, blob(len(images), large + 0.01)], 1)


def test_motion_separates_content_from_position():
    torch.manual_seed(0)
    content, steps = torch.rand(8, 3, 6, 6), directions(1)
    fixed = torch.rand(8, 2, 6, 6)
    maps = torch.cat([content, fixed, torch.zeros(8, 1, 6, 6)], 1)
    moved = [torch.cat([translate(content, *s), fixed, torch.zeros(8, 1, 6, 6)], 1) for s in steps]
    out = motion_test(maps, moved, steps)
    assert list(out["motion_verdict"]) == ["moves"] * 3 + ["stays"] * 2 + ["silent"]
    np.testing.assert_allclose(out["motion"][:5], [1, 1, 1, -1, -1])


def test_null_within_diagnoses_rejects_the_disease_unit():
    ctx = Context(cohort(40, 0), cohort(40, 1), CFG)
    fit, report = extract(ctx.fit_cohort.images), extract(ctx.report_cohort.images)
    scores = score_units(ctx, fit, report, sweep=False, metrics=False)
    units, _ = unit_table(scores, fit, report, CFG)
    table = control_table(ctx, extract, report, scores)
    assert list(units["area_category"]) == ["concept", "concept"]  # the ordinary null is fooled by the disease unit
    assert table["within_area_category"][0] == "concept" and table["within_area_label"][0] == "LV_ED"
    assert table["within_area_category"][1] != "concept"
    assert list(table["motion_verdict"]) == ["moves", "stays"]


def test_strata_and_perfect_units():
    strata = diagnosis_strata(SimpleNamespace(strata=np.array([0, 0, 1, 1]), labels=np.array([0, 1, 0, 0])))
    assert strata[2] == strata[3] and len(set(strata)) == 3
    ctx = Context(cohort(20, 0), cohort(20, 1), CFG)
    table = perfect_unit_modulation(ctx).set_index("concept")
    assert table.loc["LV_ED", "class_max"] == "B"  # larger ventricles are easier to hit on a coarse grid
