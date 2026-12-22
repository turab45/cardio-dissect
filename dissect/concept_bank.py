"""Cardiac concept bank (C1): 43 multi-label concepts derived from the RV/MYO/LV masks at ED and ES."""

from dataclasses import dataclass

import numpy as np

from .config import DISPLAY_TRANSPOSE
from .geometry import aha_mid_segments, dilate, disc, inner_band, insertion_points

RV, MYO, LV = 1, 2, 3
PHASES = ("ED", "ES")
PHASE_CONCEPTS = ("LV", "MYO", "RV", "LVepi", "heart", "endo_border", "epi_border", "RV_border", "septum", "free_wall", "AHA7", "AHA8", "AHA9", "AHA10", "AHA11", "AHA12", "RVIP_ant", "RVIP_inf", "ring", "background")
DYNAMIC_CONCEPTS = ("LV_contraction", "RV_contraction", "MYO_thickening")
CONCEPTS = tuple(f"{name}_{phase}" for phase in PHASES for name in PHASE_CONCEPTS) + DYNAMIC_CONCEPTS
INDEX = {name: i for i, name in enumerate(CONCEPTS)}

# Controls are scored but never used as a unit's label.
CONTROLS = tuple(f"{name}_{phase}" for phase in PHASES for name in ("ring", "background"))
LABEL_CONCEPTS = tuple(name for name in CONCEPTS if name not in CONTROLS)
IS_LABEL = np.array([name in LABEL_CONCEPTS for name in CONCEPTS])

_PARENT = {"LV": "LVepi", "MYO": "LVepi", "LVepi": "heart", "RV": "heart", "endo_border": "MYO", "epi_border": "MYO", "RV_border": "RV", "septum": "MYO", "free_wall": "MYO", "AHA8": "septum", "AHA9": "septum", "AHA7": "free_wall", "AHA10": "free_wall", "AHA11": "free_wall", "AHA12": "free_wall"}
PARENT = {f"{child}_{phase}": f"{parent}_{phase}" for phase in PHASES for child, parent in _PARENT.items()}
PARENT |= {"LV_contraction": "LV_ED", "RV_contraction": "RV_ED", "MYO_thickening": "MYO_ES"}

# Pairs allowed in compositional formulas: structures that touch, and a structure with its own parts.
_ADJACENT = [("LV", "MYO"), ("LV", "endo_border"), ("MYO", "RV"), ("MYO", "LVepi"), ("LV", "LVepi"), ("LVepi", "RV"), ("LVepi", "heart"), ("RV", "heart"), ("MYO", "heart"), ("LV", "heart"), ("MYO", "endo_border"), ("MYO", "epi_border"), ("RV", "RV_border"), ("RV_border", "septum"), ("RV", "septum"), ("MYO", "septum"), ("MYO", "free_wall"), ("septum", "free_wall"), ("LV", "septum"), ("LV", "free_wall"), ("septum", "RVIP_ant"), ("septum", "RVIP_inf"), ("RV", "RVIP_ant"), ("RV", "RVIP_inf"), ("MYO", "RVIP_ant"), ("MYO", "RVIP_inf")]
_ADJACENT += [("AHA7", "AHA8"), ("AHA8", "AHA9"), ("AHA9", "AHA10"), ("AHA10", "AHA11"), ("AHA11", "AHA12"), ("AHA12", "AHA7")]
_ADJACENT += [("heart", "ring"), ("RV", "ring"), ("LVepi", "ring")]
ADJACENT = {frozenset((f"{a}_{phase}", f"{b}_{phase}")) for phase in PHASES for a, b in _ADJACENT}
ADJACENT |= {frozenset(pair) for pair in (("LV_contraction", "LV_ED"), ("LV_contraction", "LV_ES"), ("LV_contraction", "MYO_ED"), ("LV_contraction", "MYO_thickening"), ("RV_contraction", "RV_ED"), ("RV_contraction", "RV_ES"), ("RV_contraction", "septum_ED"), ("MYO_thickening", "MYO_ED"), ("MYO_thickening", "MYO_ES"), ("MYO_thickening", "LV_ES"))}

# Coarse groups used in figures and group ablations.
_GROUP = {"LV": "LV", "endo_border": "LV", "LV_contraction": "LV", "MYO": "MYO", "epi_border": "MYO", "septum": "MYO", "free_wall": "MYO", "MYO_thickening": "MYO", "RV": "RV", "RV_border": "RV", "RV_contraction": "RV", "RVIP_ant": "RV insertion", "RVIP_inf": "RV insertion", "LVepi": "whole heart", "heart": "whole heart", "ring": "control", "background": "control"}
GROUPS = ("LV", "MYO", "RV", "RV insertion", "whole heart")


def base_name(concept):
    return concept if concept in DYNAMIC_CONCEPTS else concept.rsplit("_", 1)[0]


def group_of(concept):
    name = base_name(concept)
    return "MYO" if name.startswith("AHA") else _GROUP[name]


def ancestors(concept):
    chain = []
    while concept in PARENT:
        concept = PARENT[concept]
        chain.append(concept)
    return chain


def _phase_concepts(seg, valid, cfg):
    lv, myo, rv = seg == LV, seg == MYO, seg == RV
    epi = lv | myo
    heart = epi | rv
    near = dilate(heart, cfg.ring_px) & valid
    out = {"LV": lv, "MYO": myo, "RV": rv, "LVepi": epi, "heart": heart}
    out["endo_border"] = myo & dilate(lv, cfg.border_band_px)
    out["epi_border"] = myo & inner_band(epi, cfg.border_band_px)
    out["RV_border"] = inner_band(rv, cfg.border_band_px)
    out["ring"] = near & ~heart
    out["background"] = valid & ~near
    found = insertion_points(lv, myo, rv, cfg.contact_px)
    if found is not None and myo.any():
        center, anterior, inferior, p_ant, p_inf = found
        segments = aha_mid_segments(myo, center, anterior, inferior)
        out |= {f"AHA{number}": mask for number, mask in segments.items()}
        out["septum"] = segments[8] | segments[9]
        out["free_wall"] = myo & ~out["septum"]
        out["RVIP_ant"] = disc(seg.shape, p_ant, cfg.insertion_disc_px) & valid
        out["RVIP_inf"] = disc(seg.shape, p_inf, cfg.insertion_disc_px) & valid
    return out


def build_concepts(seg_ed, seg_es, valid, cfg, transpose=None):
    """Concept masks ``C x H x W`` (array orientation) and presence flags of one patient.

    Concepts that cannot be built (no RV-MYO contact) or are smaller than ``min_concept_px`` are empty and not present.
    """
    transpose = DISPLAY_TRANSPOSE[cfg.dataset] if transpose is None else transpose
    flip = (lambda a: a.T) if transpose else (lambda a: a)
    ed, es, inside = flip(np.asarray(seg_ed)), flip(np.asarray(seg_es)), flip(np.asarray(valid))
    named = {}
    for phase, seg in zip(PHASES, (ed, es)):
        named |= {f"{name}_{phase}": mask for name, mask in _phase_concepts(seg, inside, cfg).items()}
    named["LV_contraction"] = named["LV_ED"] & ~named["LV_ES"]
    named["RV_contraction"] = named["RV_ED"] & ~named["RV_ES"]
    named["MYO_thickening"] = named["MYO_ES"] & ~named["MYO_ED"]
    masks = np.zeros((len(CONCEPTS), *np.asarray(seg_ed).shape), dtype=bool)
    for name, mask in named.items():
        if mask.sum() >= cfg.min_concept_px:
            masks[INDEX[name]] = flip(mask)
    return masks, masks.any(axis=(1, 2))


@dataclass
class ConceptBank:
    """Concept masks of one cohort: ``masks`` N x C x H x W (bool) and ``present`` N x C."""

    masks: np.ndarray
    present: np.ndarray
    names: tuple = CONCEPTS

    @classmethod
    def from_segments(cls, segments, valid, cfg):
        built = [build_concepts(seg[0], seg[1], inside, cfg) for seg, inside in zip(np.asarray(segments), np.asarray(valid))]
        return cls(np.stack([masks for masks, _ in built]), np.stack([present for _, present in built]))

    def area_fraction(self, valid):
        """Mean fraction of valid pixels each concept covers."""
        return self.masks.sum(axis=(0, 2, 3)) / np.asarray(valid).sum()
