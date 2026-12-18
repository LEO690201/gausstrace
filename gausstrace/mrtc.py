"""Motion-Aware Routing and Temporal Coreset (MRTC; paper Eqs. (8)--(11))."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
import torch.nn.functional as F


@dataclass(frozen=True)
class MotionRouting:
    score: Tensor
    state: Tensor  # 0 static, 1 uncertain, 2 dynamic
    gate: Tensor


def dominant_basis_component(interpolation_weight: Tensor, motion_gate: Tensor) -> Tensor:
    r"""Return the native dominant-basis assignment $\kappa_0(i)$ for MATC.

    The caller uses this only with non-static support ``motion_gate > 0``;
    :func:`motion_descriptor` relabels the nonempty native values implicitly by
    iterating over the assignments that occur in that support.
    """
    if interpolation_weight.ndim != 2:
        raise ValueError("interpolation_weight must have shape [N, K]")
    if motion_gate.shape != (interpolation_weight.shape[0],):
        raise ValueError("motion_gate must have shape [N]")
    if (interpolation_weight < 0).any():
        raise ValueError("interpolation_weight must be non-negative")
    return interpolation_weight.argmax(dim=1)


def compile_tristate_routing(
    point_dynamic_score: Tensor,
    static_threshold: float = 0.10,
    dynamic_threshold: float = 0.65,
) -> MotionRouting:
    """Compile the fixed tri-state score and smoothstep gate in Eq. (8)."""
    if not 0.0 <= static_threshold < dynamic_threshold <= 1.0:
        raise ValueError("require 0 <= static_threshold < dynamic_threshold <= 1")
    if point_dynamic_score.ndim != 1:
        raise ValueError("point_dynamic_score must have shape [N]")
    score = point_dynamic_score.clamp(0, 1)
    normalized = ((score - static_threshold) / (dynamic_threshold - static_threshold)).clamp(0, 1)
    gate = normalized.square() * (3.0 - 2.0 * normalized)
    state = torch.where(score <= static_threshold, 0, torch.where(score >= dynamic_threshold, 2, 1))
    return MotionRouting(score=score, state=state, gate=gate)


def _binomial_smooth(centroids: Tensor) -> Tensor:
    """Apply the fixed [1,4,6,4,1]/16 temporal kernel from the paper."""
    if centroids.shape[0] < 2:
        return centroids
    values = centroids.permute(1, 2, 0).reshape(1, -1, centroids.shape[0])
    padded = F.pad(values, (2, 2), mode="replicate")
    kernel = centroids.new_tensor((1.0, 4.0, 6.0, 4.0, 1.0)).view(1, 1, 5) / 16.0
    smoothed = F.conv1d(padded, kernel.expand(values.shape[1], -1, -1), groups=values.shape[1])
    return smoothed.reshape(centroids.shape[1], centroids.shape[2], centroids.shape[0]).permute(2, 0, 1)


def motion_descriptor(
    prior_center: Tensor,
    component_id: Tensor,
    motion_gate: Tensor,
) -> tuple[Tensor, Tensor]:
    """Build Eq. (10)'s smoothed descriptor and its pre-smoothing counterpart.

    ``component_id`` is the fixed trajectory-component assignment ``kappa(i)``
    and ``motion_gate`` is the frozen tri-state gate ``m_i``.  The latter is
    used as a support test and as the component importance weight ``nu_j``.
    """
    if prior_center.ndim != 3 or prior_center.shape[-1] != 3:
        raise ValueError("prior_center must have shape [T, N, 3]")
    t, n, _ = prior_center.shape
    if component_id.shape != (n,) or motion_gate.shape != (n,):
        raise ValueError("component_id and motion_gate must have shape [N]")
    descriptors, weights = [], []
    if (motion_gate < 0).any() or (motion_gate > 1).any():
        raise ValueError("motion_gate values must lie in [0, 1]")
    for component in component_id.unique(sorted=True):
        selected = (component_id == component) & (motion_gate > 0)
        if selected.any():
            descriptors.append(prior_center[:, selected].mean(dim=1))
            weights.append(motion_gate[selected].sum())
    if not descriptors:
        return prior_center.new_zeros(t, 0), prior_center.new_zeros(t, 0)
    centroid = torch.stack(descriptors, dim=1)
    importance = torch.stack(weights) / torch.stack(weights).sum().clamp_min(1e-8)
    smoothed = _binomial_smooth(centroid)
    displacement = smoothed - smoothed[:1]
    velocity = torch.gradient(smoothed, dim=0)[0]
    raw_displacement = centroid - centroid[:1]
    raw_velocity = torch.gradient(centroid, dim=0)[0]
    scale = importance.sqrt()[None, :, None]
    descriptor = torch.cat((displacement * scale, velocity * scale), dim=-1).reshape(t, -1)
    raw_descriptor = torch.cat((raw_displacement * scale, raw_velocity * scale), dim=-1).reshape(t, -1)
    return descriptor, raw_descriptor


def _pca_projection(descriptor: Tensor, variance_ratio: float = 0.995) -> Tensor:
    centered = descriptor - descriptor.mean(dim=0, keepdim=True)
    if centered.numel() == 0:
        return centered
    _, singular, right = torch.linalg.svd(centered, full_matrices=False)
    energy = singular.square()
    keep = int(torch.searchsorted(energy.cumsum(0) / energy.sum().clamp_min(1e-8), variance_ratio).item()) + 1
    return centered @ right[:keep].T


@torch.no_grad()
def select_temporal_coreset(
    prior_center: Tensor,
    component_id: Tensor,
    motion_gate: Tensor,
    variance_ratio: float = 0.995,
    noise_multiplier: float = 1.0,
) -> Tensor:
    """Greedily select timestamps using Eqs. (10)--(11), retaining endpoints.

    The stopping tolerance is ``noise_multiplier`` times the median descriptor
    deviation caused by temporal smoothing.  The reported default is
    ``noise_multiplier=1.0``; it keeps interpolation error below the estimated
    high-frequency trajectory noise in the frozen prior.
    """
    descriptor, raw_descriptor = motion_descriptor(prior_center, component_id, motion_gate)
    frames = descriptor.shape[0]
    if noise_multiplier <= 0:
        raise ValueError("noise_multiplier must be positive")
    if frames <= 16 or descriptor.shape[1] == 0:
        return torch.arange(frames, device=descriptor.device)
    feature = _pca_projection(descriptor, variance_ratio)
    if feature.numel() == 0 or feature.var(unbiased=False).abs() <= 1e-12:
        return torch.arange(frames, device=descriptor.device)
    tolerance = noise_multiplier * (raw_descriptor - descriptor).norm(dim=-1).median()
    selected = {0, frames - 1}
    while True:
        candidates = []
        ordered = sorted(selected)
        for lower, upper in zip(ordered[:-1], ordered[1:]):
            for time in range(lower + 1, upper):
                fraction = (time - lower) / (upper - lower)
                estimate = (1.0 - fraction) * feature[lower] + fraction * feature[upper]
                candidates.append(((feature[time] - estimate).norm(), time))
        if not candidates:
            break
        error, timestamp = max(candidates, key=lambda item: float(item[0]))
        if error <= tolerance:
            break
        selected.add(timestamp)
    return torch.tensor(sorted(selected), dtype=torch.long, device=descriptor.device)


@torch.no_grad()
def project_temporal_controls(value: Tensor, representative_times: Tensor) -> Tensor:
    """Overwrite non-representative temporal entries by bracketing interpolation.

    This is the hard post-update projection in the paper: dense tensors remain
    stored, but only selected entries carry independent temporal controls.
    ``value`` may be a local residual ``[T, N, 3]``, grouped translation
    ``[T, G, 3]``, or any other time-indexed parameter tensor.
    """
    if value.ndim < 1:
        raise ValueError("value must have a leading time dimension")
    if representative_times.ndim != 1 or representative_times.numel() == 0:
        raise ValueError("representative_times must be a nonempty [S] tensor")
    selected = representative_times.to(device=value.device, dtype=torch.long).unique(sorted=True)
    if selected[0] != 0 or selected[-1] != value.shape[0] - 1:
        raise ValueError("representative_times must include both sequence endpoints")
    projected = value.clone()
    for left, right in zip(selected[:-1].tolist(), selected[1:].tolist()):
        span = right - left
        for time in range(left + 1, right):
            fraction = (time - left) / span
            projected[time] = (1.0 - fraction) * value[left] + fraction * value[right]
    return projected
