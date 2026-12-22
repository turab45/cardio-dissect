"""Synthetic hearts in display orientation: LV disc, MYO ring, RV crescent on the image left."""

import numpy as np

from dissect.geometry import disc


def heart(size=96, center=(48, 52), lv=13, wall=6, rv=True, gap=0):
    epi = disc((size, size), center, lv + wall)
    seg = np.zeros((size, size), dtype=np.int16)
    if rv:
        blob = disc((size, size), (center[0], center[1] - lv - wall + 2 - gap), 15) & ~disc((size, size), center, lv + wall + gap)
        blob[:, center[1] :] = False
        seg[blob] = 1
    seg[epi] = 2
    seg[disc((size, size), center, lv)] = 3
    return seg


def pair(**kwargs):
    return heart(**kwargs), heart(**{**kwargs, "lv": 8, "wall": 9})
