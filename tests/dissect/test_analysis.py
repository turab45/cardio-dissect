"""T8-T10: oracle recovery, probes, compositions, modulation and ablation on synthetic hearts."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hearts import pair

from dissect.ablation import mean_channels, pooled_head, set_effects
from dissect.compositional import FormulaBank, compose_layer, evaluate, text
from dissect.concept_bank import INDEX, IS_LABEL, ConceptBank
from dissect.config import DissectConfig
from dissect.layers import tail
from dissect.matching import match_units
from dissect.modulation import modulate_layer
from dissect.net2vec import fit_path, probe_layer
from dissect.oracle import audit_rows, oracle_maps
from dissect.scoring import Context, score_units, sweep_table, stability_table, unit_table

CFG = DissectConfig(dataset="mnms2_sax", n_permutations=1000, n_label_permutations=300, auc_bins=512)


def cohort(n, seed):
    rng = np.random.default_rng(seed)
    segments = np.stack([np.stack(pair(center=(48 + rng.integers(-12, 13), 52 + rng.integers(-12, 13)), lv=int(rng.integers(10, 16)))) for _ in range(n)])
    valid = np.ones((n, 96, 96), dtype=bool)
    return SimpleNamespace(bank=ConceptBank.from_segments(segments, valid, CFG), valid=valid, strata=np.zeros(n, int), labels=np.arange(n) % 2, classes=("A", "B"), images=torch.zeros(n, 2, 96, 96))


@pytest.fixture(scope="module")
def ctx():
    return Context(cohort(20, 0), cohort(16, 1), CFG)


def maps_of(ctx, names, grid=24):
    return [oracle_maps(m[:, [INDEX[n] for n in names]], grid, 0, 0, np.random.default_rng(0)) for m in (ctx.fit.masks, ctx.report.masks)]


def test_t8_full_resolution_oracle(ctx):
    maps = [oracle_maps(m, 96, 0, 0, np.random.default_rng(0)) for m in (ctx.fit.masks, ctx.report.masks)]
    rows = audit_rows(score_units(ctx, *maps, sweep=False), {})
    for metric in ("iou_area", "ciou_area", "auprc", "pearson", "pearson_calibrated"):
        failed = [r["concept"] for r in rows if r["metric"] == metric and not r["recovered"]]
        assert not failed, (metric, failed)


def test_t9_probe_finds_the_unit(ctx):
    fit, report = maps_of(ctx, ["LV_ED", "RV_ED", "MYO_ED"])
    noise = lambda n: torch.randn(n, 5, 24, 24)
    fit, report = torch.cat([fit, noise(20)], 1), torch.cat([report, noise(16)], 1)
    table = probe_layer(ctx, fit, report, score_units(ctx, fit, report, sweep=False, metrics=False)).set_index("concept")
    assert list(table.loc[["LV_ED", "RV_ED", "MYO_ED"], "single_unit"]) == [0, 1, 2]
    assert (table.loc[["LV_ED", "RV_ED", "MYO_ED"], "combined_ciou"] > 0.7).all()
    assert table.loc["LV_ED", "units_for_90"] <= 2
    # a region no single unit holds needs a combination
    assert table.loc["heart_ED", "combined_ciou"] > 1.2 * table.loc["heart_ED", "single_ciou"] and table.loc["heart_ED", "units_for_90"] >= 2


def test_t9_l1_path_is_monotone():
    rng = torch.Generator().manual_seed(0)
    X = torch.randn(3000, 20, generator=rng)
    Y = ((X[:, :4].sum(1) + 0.5 * torch.randn(3000, generator=rng)) > 1).float()[:, None]
    W, _ = fit_path(X, Y, (0.0, 1e-3, 1e-2, 5e-2, 1e-1), 500)
    count = (W != 0).sum(1)[:, 0].tolist()
    assert count == sorted(count, reverse=True) and count[0] == 20 and 1 <= count[-1] <= 4


def test_compositions(ctx):
    target = [m[:, INDEX["LV_ED"]] | m[:, INDEX["septum_ED"]] for m in (ctx.fit.masks, ctx.report.masks)]
    fit, report = (torch.from_numpy(m).float()[:, None] for m in target)
    scores = score_units(ctx, fit, report, sweep=False, metrics=False)
    scores.arrays["quantiles"][:] = 0.5
    scores = score_units_with(ctx, fit, report, 0.5, scores)
    bank = FormulaBank(ctx)
    row = compose_layer(ctx, bank, fit, report, scores, np.array([0])).iloc[0]
    assert row["iou"] > 0.999 and row["kept"] and row["length"] == 2
    members = ctx.report.masks.transpose(0, 2, 3, 1)
    best = next(f for f in bank.formulas if text(f) == row["formula"])
    assert np.array_equal(evaluate(best, members), target[1])


def score_units_with(ctx, fit, report, level, scores):
    """Base-mode scores at a fixed threshold (binary maps have no useful 0.5% quantile)."""
    from dissect.native import pack

    for name, cohort_maps, masks in (("fit", fit, ctx.fit), ("report", report, ctx.report)):
        bits = pack(masks.upsample(cohort_maps).numpy(), np.full(cohort_maps.shape[1], level))
        if name == "fit":
            scores.arrays["fit_iou"] = masks.matched(bits)[0]
        else:
            scores.tests["base"] = masks.iou_test(bits, ctx.permutations)
    return scores


def test_modulation_finds_class_specific_unit(ctx):
    labels = torch.as_tensor(ctx.report_cohort.labels).float()[:, None, None]
    lv, rv = (torch.from_numpy(ctx.report.masks[:, INDEX[n]]).float() for n in ("LV_ED", "RV_ED"))
    maps = torch.stack([lv * labels + rv * (1 - labels), lv], 1)  # unit 0 sees the LV only in class B
    table = modulate_layer(ctx, maps, np.full(2, 0.5), np.array([0, 1]), np.full(2, INDEX["LV_ED"]))
    assert table["class_max"][0] == "B" and table["q"][0] < 0.01 and table["mi"][0] > 0.9 and table["p"][1] > 0.5


def test_unit_table_and_sweep(ctx):
    fit, report = maps_of(ctx, ["LV_ED", "RV_ES"])
    scores = score_units(ctx, fit, report)
    units, q = unit_table(scores, fit, report, CFG)
    assert list(units["area_category"]) == ["concept"] * 2 and list(units["area_label"]) == ["LV_ED", "RV_ES"]
    counts, labels = sweep_table(scores, CFG)
    assert len(counts) == 7 + 1 + 3 and len(stability_table(labels, CFG)) == 14
    assert q["area"].shape == (2, 43) and (q["area"][:, ~IS_LABEL] == 1).all()


@pytest.mark.parametrize("tag,name", [("resnet18", "encoder.layer4"), ("densenet121", "encoder.features.norm5"), ("efficientnet_b0", "encoder.features.8"), ("mobilenet_v3_small", "encoder.features.12"), ("convnext_tiny", "encoder.features.7")])
def test_t10_ablation(tag, name):
    from semcg.models import EDES2DClassifier, feature_layer

    torch.manual_seed(0)
    model = EDES2DClassifier(tag, "stacked", "randinit", 5).eval()
    images, labels = torch.randn(4, 2, 96, 96), torch.tensor([0, 1, 2, 3])
    store = []
    layer = feature_layer(model, name)[1]
    handle = layer.register_forward_hook(lambda m, i, o: store.append(o.detach().clone()))
    with torch.no_grad():
        clean = model(images)
        handle.remove()
        maps = store[0]
        assert torch.allclose(tail(model, name)(maps.clone()), clean, atol=1e-5)
        mean = maps.mean(0)
        with mean_channels(layer, [], mean):
            assert torch.equal(model(images), clean)
        channels = [0, 3, 7]
        with mean_channels(layer, channels, mean):
            hooked = model(images)
        pool, head = pooled_head(model, name)
        sets = torch.zeros(2, maps.shape[1], dtype=torch.bool)
        sets[1, channels] = True
        recall, logit = set_effects(pool(maps), pool(mean[None])[0], head, sets, labels, 5, clean)
    expected = (clean - hooked).gather(1, labels[:, None])[:, 0]
    np.testing.assert_allclose(logit[0][:4], 0, atol=1e-5)
    np.testing.assert_allclose(logit[1][:4], expected.numpy(), atol=1e-4)
    assert not recall[0][:4].any()


def test_matching_recovers_permutation():
    a = torch.randn(10, 12, 6, 6)
    order = torch.randperm(12)
    partner, r = match_units(a, a[:, order] * 2 + 0.01 * torch.randn(10, 12, 6, 6))
    assert np.array_equal(order.numpy()[partner], np.arange(12)) and r.min() > 0.99
