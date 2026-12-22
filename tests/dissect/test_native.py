"""The bit-packed kernels equal the dense reference."""

import numpy as np
import pytest
import torch
from hearts import pair

from dissect.concept_bank import ConceptBank
from dissect.config import DissectConfig
from dissect.native import PackedMasks, border, pack, permutation_indices, popcounts
from dissect.scores import Masks, area_iou_test, auc_test, inner_border, iou_test, pearson_test, rank_statistics

CFG = DissectConfig(dataset="mnms2_sax")


@pytest.fixture(scope="module", params=[False, True], ids=["full", "padded"])
def setup(request):
    rng = np.random.default_rng(0)
    segments = np.stack([np.stack(pair(center=(48 + rng.integers(-12, 13), 52 + rng.integers(-12, 13)), lv=int(rng.integers(10, 16)))) for _ in range(9)])
    valid = np.ones((9, 96, 96), dtype=bool)
    if request.param:
        valid[4:, 90:] = False
    masks = ConceptBank.from_segments(segments, valid, CFG).masks
    perms = permutation_indices([0] * 4 + [1] * 5, 300, 1)
    matrix = torch.zeros(300, 81).scatter_(1, torch.as_tensor(np.arange(9) * 9 + perms).long(), 1.0)
    maps = torch.randn(9, 6, 12, 12)
    maps[:, 1] = maps[:, 1].clamp(min=0)
    maps[:, 2] = 0
    return PackedMasks(masks, valid), Masks(masks, valid, torch.device("cpu"), borders=True), perms, matrix, maps


def same(native, dense, atol=1e-5):
    dense = dense.numpy()
    for key in ("score", "null_mean", "null_sd", "corrected"):
        np.testing.assert_allclose(native[key], dense[key], atol=atol * (20 if key == "null_sd" else 1), err_msg=key)
    np.testing.assert_allclose(native["p"], dense["p"], atol=2 / 301)


@pytest.mark.parametrize("level", [-0.5, 0.0, 1.5])
def test_iou_and_boundary(setup, level):
    packed, dense, perms, matrix, maps = setup
    values = packed.upsample(maps)
    bits = pack(values.numpy(), np.full(6, level))
    active = dense.upsample(maps) > level
    assert np.array_equal(popcounts(bits), active.sum(2).numpy())
    same(packed.iou_test(bits, perms), iou_test(dense, active, matrix))
    same(packed.iou_test(bits, perms, borders=True), iou_test(dense, active, matrix, borders=True))


def test_area_mode(setup):
    packed, dense, perms, matrix, maps = setup
    limits = np.random.default_rng(3).normal(0.5, 0.5, (6, packed.c)).astype(np.float32)
    values = packed.upsample(maps)
    bits = np.stack([pack(values.numpy(), limits[:, c]) for c in range(packed.c)], 1)
    same(packed.area_test(bits, perms), area_iou_test(dense, dense.upsample(maps), torch.as_tensor(limits), matrix))


def test_linear_scores(setup):
    packed, dense, perms, matrix, maps = setup
    values = packed.upsample(maps)
    same(packed.pearson_test(maps, values, perms), pearson_test(dense, dense.upsample(maps), matrix), 1e-4)
    ranks, ap = rank_statistics(dense, dense.upsample(maps), 128)
    native, ap_native = packed.auc_test(dense, values, perms, 128)
    same(native, auc_test(dense, ranks, matrix), 1e-4)
    np.testing.assert_allclose(ap_native, ap.numpy())


def test_border_wide_rows():
    mask = np.random.default_rng(0).random((3, 2, 40, 130)) > 0.2
    bits = border(pack(mask.astype(np.float32), np.full(3, 0.5)), 40, 130, 2)
    expected = inner_border(torch.as_tensor(mask).float(), 2).numpy()
    assert np.array_equal(bits, pack(expected, np.full(3, 0.5)))
