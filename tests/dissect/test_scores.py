"""T1, T5-T7: baseline equals SemCG; null, categories and histogram metrics are exact."""

import numpy as np
import pytest
import torch
from hearts import heart, pair
from scipy import ndimage as ndi
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.stats.multitest import multipletests

from dissect.calibration import atlas_maps, benjamini_hochberg, categorise, holm
from dissect.concept_bank import CONCEPTS, INDEX, ConceptBank
from dissect.config import DissectConfig
from dissect.scores import Masks, ap_from_hist, ap_from_hists, area_iou_test, auc_from_hist, auc_test, inner_border, iou_test, observed_iou, pearson_test, permutation_matrix, rank_statistics
from dissect.thresholds import area_matched, unit_quantile
from semcg.concepts import activation_thresholds, concept_profiles, phase_encode

CFG = DissectConfig(dataset="mnms2_sax", n_permutations=2000)
CPU = torch.device("cpu")
BASE = [INDEX[f"{structure}_{phase}"] for phase in ("ED", "ES") for structure in ("RV", "MYO", "LV")]


@pytest.fixture(scope="module")
def cohort():
    rng = np.random.default_rng(0)
    segments = np.stack([np.stack(pair(center=(48 + rng.integers(-12, 13), 52 + rng.integers(-12, 13)), lv=int(rng.integers(10, 16)))) for _ in range(12)])
    valid = np.ones((12, 96, 96), dtype=bool)
    return segments, Masks(ConceptBank.from_segments(segments, valid, CFG).masks, valid, CPU, borders=True)


def test_t1_random(cohort):
    segments, masks = cohort
    maps = torch.randn(12, 7, 12, 12)
    tau = activation_thresholds(maps, 0.005)
    ours = unit_quantile(maps, [0.005])
    np.testing.assert_allclose(ours[:, 0].numpy(), tau, rtol=1e-6)
    S = concept_profiles(maps, phase_encode(torch.as_tensor(segments)), tau)
    scores, _ = observed_iou(masks, masks.upsample(maps), ours.float(), strict=False)
    np.testing.assert_allclose(scores[:, 0, BASE].numpy(), S[:, 1:7], atol=1e-6)


def test_t5_null(cohort):
    _, masks = cohort
    values = masks.upsample(torch.randn(12, 5, 12, 12))
    active = values > 1.0
    identity = torch.eye(12).reshape(1, -1)
    test = iou_test(masks, active, identity)
    assert torch.allclose(test.mean, test.observed)
    direct = lambda order: torch.stack([torch.stack([(active[k] & masks.flat[order, c].bool()).sum() / (active[k] | masks.flat[order, c].bool()).sum() for c in range(masks.c)]) for k in range(5)])
    assert torch.allclose(test.observed, direct(torch.arange(12)), atol=1e-6)
    strata = np.array([0] * 5 + [1] * 7)
    one = permutation_matrix(strata, 1, 3, CPU)
    order = one.reshape(12, 12).argmax(1)
    assert (np.sort(order[:5]) == np.arange(5)).all()  # vendors stay separate
    assert torch.allclose(iou_test(masks, active, one).mean, direct(order), atol=1e-6)


def test_t5_area_mode_matches_shared_threshold(cohort):
    _, masks = cohort
    values = masks.upsample(torch.randn(12, 4, 12, 12))
    perms = permutation_matrix(np.zeros(12), 50, 0, CPU)
    shared = torch.full((4, masks.c), 0.7)
    a, b = area_iou_test(masks, values, shared, perms), iou_test(masks, values > 0.7, perms)
    assert torch.allclose(a.observed, b.observed) and torch.allclose(a.mean, b.mean, atol=1e-6) and torch.equal(a.p, b.p)


def test_t6_categories(cohort):
    _, masks = cohort
    perms = permutation_matrix(np.zeros(12), CFG.n_permutations, 1, CPU)
    names = ["LV_ED", "MYO_ES", "RV_ED"]
    index = [INDEX[name] for name in names]
    truth = masks.flat[:, index].reshape(12, 3, 96, 96)
    atlas = atlas_maps(masks, 12)[:, index]
    values = masks.upsample(torch.cat([truth, atlas], 1))
    thresholds = area_matched(values, masks.n_valid, masks.area[index] / masks.n_valid)
    active = values > torch.stack([thresholds[i, i % 3] for i in range(6)])[:, None, None]
    active[:3] = values[:3] > 0.5
    units, _ = categorise(iou_test(masks, active, perms).numpy(), (active.float().mean((1, 2))).numpy(), CFG)
    assert list(units["category"]) == ["concept"] * 3 + ["location"] * 3
    assert list(units["label"][:3]) == names
    assert np.allclose(units["ciou"][3:], 0, atol=1e-5)


def test_t7_histogram_metrics(cohort):
    _, masks = cohort
    rng = np.random.default_rng(2)
    maps = torch.as_tensor(rng.standard_normal((12, 3, 24, 24)), dtype=torch.float32)
    maps[:, 1] = maps[:, 1].clamp(min=0)  # ReLU-like ties
    values = masks.upsample(maps)
    ranks, ap = rank_statistics(masks, values, 512)
    identity = torch.eye(12).reshape(1, -1)
    auc, pearson = auc_test(masks, ranks, identity).observed, pearson_test(masks, values, identity).observed
    for k in range(3):
        for name in ("LV_ED", "septum_ES", "RVIP_ant_ED"):
            y, a = masks.flat[:, INDEX[name]].reshape(-1).numpy(), values[k].reshape(-1).numpy()
            assert abs(auc[k, INDEX[name]] - roc_auc_score(y, a)) < 1e-3
            assert abs(ap[k, INDEX[name]] - average_precision_score(y, a)) < 1e-3
            assert abs(pearson[k, INDEX[name]] - np.corrcoef(y, a)[0, 1]) < 1e-4
    pos, neg = rng.integers(0, 50, 64), rng.integers(1, 50, 64)
    y, a = np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], np.r_[np.repeat(np.arange(64), pos), np.repeat(np.arange(64), neg)]
    assert abs(auc_from_hist(pos, neg) - roc_auc_score(y, a)) < 1e-9 and abs(ap_from_hist(pos, neg) - average_precision_score(y, a)) < 1e-9
    assert abs(float(ap_from_hists(torch.tensor(pos).double(), torch.tensor(pos + neg).double())) - ap_from_hist(pos, neg)) < 1e-9


def test_border_matches_scipy():
    mask = heart() > 0
    mask[:30] |= np.random.default_rng(0).random((30, 96)) > 0.3
    ours = inner_border(torch.as_tensor(mask).float()[None, None], 2)[0, 0].bool().numpy()
    assert np.array_equal(ours, mask & ~ndi.binary_erosion(mask, iterations=2))


def test_t10_multiple_testing():
    p = np.random.default_rng(0).random(200) ** 3
    np.testing.assert_allclose(benjamini_hochberg(p), multipletests(p, method="fdr_bh")[1])
    np.testing.assert_allclose(holm(p), multipletests(p, method="holm")[1])


def test_area_matched_covers_the_requested_area(cohort):
    _, masks = cohort
    values = masks.upsample(torch.randn(12, 4, 6, 6))
    fractions = masks.area / masks.n_valid
    thresholds = area_matched(values, masks.n_valid, fractions)
    covered = torch.stack([(values > thresholds[:, c, None, None]).float().mean((1, 2)) for c in range(masks.c)], 1)
    assert torch.allclose(covered, fractions.expand_as(covered), atol=1e-3)
    assert len(CONCEPTS) == masks.c == 43


@pytest.mark.data
def test_t1_real_checkpoint():
    from dissect.data import load_cohorts
    from dissect.layers import extract_layers, resolve_stages, tail
    from semcg.models import load_classifier

    cfg = DissectConfig(dataset="acdc")
    fit, report = load_cohorts(cfg)
    device = cfg.semcg.device
    model = load_classifier("resnet34", cfg.semcg)
    stages = resolve_stages("resnet34", model, report.images[:1], device)
    name = model.feature_layer_candidates[-1]
    maps = extract_layers(model, fit.images, [name], device)[name].cpu()
    tau = activation_thresholds(maps, cfg.alpha)
    S = concept_profiles(maps, phase_encode(fit.segments), tau)
    masks = Masks(fit.bank.masks, fit.valid, CPU)
    pick = torch.arange(0, maps.shape[1], 8)
    scores, _ = observed_iou(masks, masks.upsample(maps[:, pick]), unit_quantile(maps, [cfg.alpha])[pick].float(), strict=False)
    np.testing.assert_allclose(scores[:, 0, BASE].numpy(), S[pick, 1:7], atol=1e-6)
    with torch.no_grad():
        logits = model(report.images[:8].to(device))
        for stage, maps in extract_layers(model, report.images[:8], stages, device).items():
            assert torch.allclose(tail(model, stage)(maps), logits, atol=1e-4)


def test_shift_verdicts(cohort):
    """A unit that reads the image follows the heart; a unit with a fixed map stays."""
    from types import SimpleNamespace

    from dissect.native import PackedMasks
    from dissect.shift import shift_test

    _, masks = cohort
    lv = masks.flat[:, INDEX["LV_ED"]].reshape(12, 1, 96, 96)
    ctx = SimpleNamespace(cfg=CFG.replace(shift_px=16), report=PackedMasks(masks.flat.reshape(12, 43, 96, 96).bool().numpy(), np.ones((12, 96, 96), bool)), report_cohort=SimpleNamespace(images=lv))
    out = shift_test(ctx, lambda images: torch.cat([images, lv, torch.zeros_like(lv)], 1), np.full(3, 0.5), np.full(3, INDEX["LV_ED"]), 100)
    assert list(out["shift_verdict"]) == ["follows", "stays", "silent"]
    assert out["follow"][0] == 1 and out["follow"][1] == -1
