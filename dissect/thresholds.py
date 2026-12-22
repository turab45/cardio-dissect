"""Activation thresholds: per-unit quantiles, area-matched thresholds and activation ranges."""

import torch


def unit_quantile(maps, q):
    """(1 - q) quantiles of every unit over all images and positions of the layer grid: K x len(q), float64.

    Linear interpolation, as ``semcg.concepts.activation_thresholds`` (numpy's default).
    """
    values = maps.transpose(0, 1).reshape(maps.shape[1], -1).sort(1).values.double()
    position = (1 - torch.as_tensor(q, dtype=torch.float64, device=maps.device)) * (values.shape[1] - 1)
    low = position.floor().long()
    high = (low + 1).clamp(max=values.shape[1] - 1)
    return values[:, low] + (values[:, high] - values[:, low]) * (position - low)


def just_below(x):
    return torch.nextafter(x, torch.full_like(x, float("-inf")))


def saturation_safe(thresholds, maps):
    """Lower thresholds (K x Q) that equal the unit's maximum by one float step, so that ``A > T`` keeps its peak plateau.

    Without this a saturated unit (its top value fills more than the requested quantile) would have an empty mask.
    """
    top = maps.transpose(0, 1).flatten(1).amax(1)[:, None]
    return torch.where(thresholds >= top, just_below(top.expand_as(thresholds)), thresholds)


def area_matched(values, n_valid, fractions):
    """Thresholds (K x C) above which a unit's *upsampled* map covers the mean area fraction of each concept.

    The quantile is taken after upsampling: bilinear interpolation lowers peaks, so a quantile of the layer grid
    would not give the intended area. Padding is -inf and therefore never selected. If the quantile falls inside a
    plateau of equal values, the plateau is included when that brings the area closer to the target, except for the
    lowest plateau (the zeros of a ReLU unit), which is background.
    """
    ordered = values.reshape(values.shape[0], -1).sort(1, descending=True).values
    rank = (torch.as_tensor(fractions, device=values.device) * n_valid).round().long().clamp(1, ordered.shape[1] - 1)
    limit = ordered[:, rank]
    ascending = -ordered
    above = torch.searchsorted(ascending.contiguous(), -limit.contiguous())  # pixels strictly above the threshold
    reached = torch.searchsorted(ascending.contiguous(), -limit.contiguous(), right=True)  # pixels at or above it
    lowest = torch.where(torch.isfinite(ordered), ordered, torch.full_like(ordered, float("inf"))).amin(1, keepdim=True)
    include = ((reached - rank).abs() < (above - rank).abs()) & (limit > lowest)
    return torch.where(include, just_below(limit), limit)


def activation_ranges(maps, n_ranges=3, n_samples=4096, iterations=30):
    """Boundaries (K x (n_ranges + 1)) of 1-D k-means clusters of each unit's non-zero activations, low to high.

    Runs on ``n_samples`` evenly spaced order statistics per unit; the first bound is just above zero or the
    minimum and the last is +inf, so range r is ``bounds[r] < A <= bounds[r + 1]``.
    """
    values = maps.transpose(0, 1).reshape(maps.shape[1], -1).sort(1).values
    negative = (values < 0).sum(1, keepdim=True)
    nonzero = (values != 0).sum(1, keepdim=True).clamp(min=1)
    position = (torch.linspace(0, 1, n_samples, device=maps.device)[None] * (nonzero - 1)).long()
    position = torch.where(position < negative, position, position + (values == 0).sum(1, keepdim=True)).clamp(max=values.shape[1] - 1)
    sample = values.gather(1, position)
    centers = sample[:, torch.linspace(0, n_samples - 1, 2 * n_ranges + 1, device=maps.device).long()[1::2]]
    for _ in range(iterations):
        nearest = (sample[..., None] - centers[:, None]).abs().argmin(-1)
        weight = torch.nn.functional.one_hot(nearest, n_ranges).float()
        size = weight.sum(1)
        centers = torch.where(size > 0, (weight * sample[..., None]).sum(1) / size.clamp(min=1), centers).sort(1).values
    middle = (centers[:, 1:] + centers[:, :-1]) / 2
    low = torch.where(values[:, :1] < 0, torch.full_like(values[:, :1], float("-inf")), torch.zeros_like(values[:, :1]))
    return torch.cat([low, middle, torch.full_like(low, float("inf"))], 1)
