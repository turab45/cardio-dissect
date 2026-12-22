"""T2-T4: concept algebra, AHA orientation and missing structures."""

import numpy as np
import pytest
from hearts import heart, pair

from dissect.concept_bank import ADJACENT, CONCEPTS, DISPLAY_TRANSPOSE, INDEX, PARENT, build_concepts
from dissect.config import DissectConfig

CFG = DissectConfig()
VALID = np.ones((96, 96), dtype=bool)


def bank(ed, es, valid=VALID, transpose=False):
    masks, present = build_concepts(ed, es, valid, CFG, transpose=transpose)
    return (lambda name: masks[INDEX[name]]), (lambda name: bool(present[INDEX[name]])), masks


def test_t2_algebra():
    ed, es = pair()
    valid = VALID.copy()
    valid[:, 92:] = False
    m, present, masks = bank(ed, es, valid)
    assert not (masks & ~valid).any()
    for phase in ("ED", "ES"):
        assert np.array_equal(m(f"septum_{phase}") | m(f"free_wall_{phase}"), m(f"MYO_{phase}"))
        assert not (m(f"septum_{phase}") & m(f"free_wall_{phase}")).any()
        segments = np.stack([m(f"AHA{i}_{phase}") for i in range(7, 13)])
        assert np.array_equal(segments.sum(0), m(f"MYO_{phase}").astype(int))
        assert np.array_equal(m(f"heart_{phase}").astype(int) + m(f"ring_{phase}") + m(f"background_{phase}"), valid.astype(int))
    for child, parent in PARENT.items():
        assert not (m(child) & ~m(parent)).any(), (child, parent)
    assert all(present(name) for name in CONCEPTS)
    assert all(a in INDEX and b in INDEX for a, b in map(tuple, ADJACENT))


def test_t3_orientation():
    m, _, _ = bank(heart(), heart())
    row = lambda name: np.nonzero(m(name))[0].mean()
    col = lambda name: np.nonzero(m(name))[1].mean()
    assert row("RVIP_ant_ED") < 48 < row("RVIP_inf_ED") and col("RVIP_ant_ED") < 52 and col("RVIP_inf_ED") < 52
    assert row("AHA8_ED") < row("AHA9_ED") and col("AHA8_ED") < 52 and col("AHA9_ED") < 52
    angle = [np.degrees(np.arctan2(48 - row(f"AHA{i}_ED"), col(f"AHA{i}_ED") - 52)) % 360 for i in (7, 8, 9, 10, 11, 12)]
    steps = np.diff(np.r_[angle, angle[0] + 360]) % 360
    assert (steps > 0).all() and np.isclose(steps.sum(), 360)  # 7 to 12 in counter-clockwise order
    assert 45 < angle[0] < 135 and 225 < angle[3] < 315  # 7 anterior (top), 10 inferior (bottom)


def test_t3_transposed_storage():
    ed, es = pair()
    _, _, display = bank(ed, es)
    _, _, stored = bank(ed.T, es.T, transpose=True)
    assert np.array_equal(stored, display.transpose(0, 2, 1))
    assert DISPLAY_TRANSPOSE == {"acdc": True, "mnms2_sax": False}


@pytest.mark.parametrize("seg", [heart(rv=False), heart(gap=6)])
def test_t4_missing_contact(seg):
    _, present, _ = bank(seg, seg)
    for name in ("septum", "free_wall", "RVIP_ant", "RVIP_inf", *(f"AHA{i}" for i in range(7, 13))):
        assert not present(f"{name}_ED")
    assert present("LV_ED") and present("MYO_ED")


def test_t4_empty_lv():
    empty = np.zeros((96, 96), dtype=np.int16)
    _, present, _ = bank(heart(), empty)
    assert present("LV_ED") and not present("LV_ES") and not present("septum_ES")
