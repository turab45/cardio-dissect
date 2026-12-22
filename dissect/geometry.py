"""Short-axis heart geometry on display-oriented masks (anterior up, RV on the image left)."""

import numpy as np
from scipy import ndimage as ndi


def angles(mask, center):
    """Angle in degrees [0, 360) of every mask pixel, counter-clockwise as displayed (rows point down), and its row/column."""
    y, x = np.nonzero(mask)
    return np.degrees(np.arctan2(-(y - center[0]), x - center[1])) % 360, y, x


def dilate(mask, px):
    return ndi.binary_dilation(mask, iterations=px) if px else mask.copy()


def inner_band(mask, px):
    """The ``px``-wide inner border of ``mask``."""
    return mask & ~ndi.binary_erosion(mask, iterations=px)


def disc(shape, center, radius):
    y, x = np.ogrid[: shape[0], : shape[1]]
    return (y - center[0]) ** 2 + (x - center[1]) ** 2 <= radius**2


def insertion_points(lv, myo, rv, contact_px=2):
    """LV centroid, angles of the anterior and inferior ends of the RV-MYO contact arc, and the two end pixels.

    ``None`` when the LV or RV is missing or the RV does not touch the myocardium.
    """
    if not lv.any() or not rv.any():
        return None
    center = ndi.center_of_mass(lv)
    epi = lv | myo
    contact = inner_band(epi, 1) & dilate(rv, contact_px)
    if contact.sum() < 3:
        return None
    a, y, x = angles(contact, center)
    order = np.argsort(a)
    a, y, x = a[order], y[order], x[order]
    i = int(np.diff(np.r_[a, a[0] + 360]).argmax())  # the largest gap is the part of the ring the RV does not touch
    start, end = (i + 1) % len(a), i  # the arc runs counter-clockwise from anterior (start) to inferior (end)
    return center, a[start], a[end], (y[start], x[start]), (y[end], x[end])


def aha_mid_segments(myo, center, anterior, inferior):
    """AHA 7-12: 8 and 9 halve the septal arc between the insertion points; 10, 11, 12, 7 quarter the rest."""
    a, y, x = angles(myo, center)
    rel = (a - anterior) % 360
    septal = (inferior - anterior) % 360
    free = np.clip(((rel - septal) / ((360 - septal) / 4)).astype(int), 0, 3)
    segment = np.where(rel < septal, np.where(rel < septal / 2, 8, 9), np.array([10, 11, 12, 7])[free])
    out = {}
    for number in range(7, 13):
        mask = np.zeros_like(myo)
        mask[y[segment == number], x[segment == number]] = True
        out[number] = mask
    return out
