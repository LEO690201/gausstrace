"""Trajectory-Basis Motion Modeling (TBMM; paper Eqs. (5)--(7)).

The functions in this file only compile frozen feed-forward priors and decode
the motion representation.  Rendering, topology adaptation, and data loading
belong to the full training system and are deliberately outside this code
supplement.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def rotation_6d_to_matrix(rotation_6d: Tensor) -> Tensor:
    """Map the blended continuous 6D rotation representation to SO(3)."""
    first = F.normalize(rotation_6d[..., :3], dim=-1)
    second_raw = rotation_6d[..., 3:]
    second = F.normalize(second_raw - (first * second_raw).sum(-1, keepdim=True) * first, dim=-1)
    third = torch.cross(first, second, dim=-1)
    return torch.stack((first, second, third), dim=-1)


def _global_standardize(values: Tensor, active: Tensor) -> Tensor:
    """Scale one descriptor block by the global std over active bases only."""
    return values / values[active].std(unbiased=False).clamp_min(1e-8)


def _source_relative_rotation(basis_rotation_6d: Tensor) -> Tensor:
    """Decode 6D rotations and express every basis rotation relative to frame 0."""
    rotation = rotation_6d_to_matrix(basis_rotation_6d)
    return rotation @ rotation[:1].transpose(-1, -2)


def _source_relative_translation(basis_translation: Tensor) -> Tensor:
    """Express every frozen basis translation relative to canonical frame 0."""
    return basis_translation - basis_translation[:1]


def _pca_without_whitening(values: Tensor, output_dim: int = 16) -> Tensor:
    """Reduce frozen token descriptors without whitening or learned parameters."""
    if values.shape[0] <= 1:
        return values
    centered = values - values.mean(dim=0, keepdim=True)
    _, _, right = torch.linalg.svd(centered, full_matrices=False)
    return centered @ right[: min(output_dim, right.shape[0])].T


def _token_descriptor(basis_token: Tensor, num_bases: int) -> Tensor:
    """Concatenate normalized source and temporal-mean frozen tokens, then PCA."""
    if basis_token.ndim == 2:
        if basis_token.shape[0] != num_bases:
            raise ValueError("basis_token must have shape [K, D] or [T, K, D]")
        source = temporal_mean = basis_token
    elif basis_token.ndim == 3:
        if basis_token.shape[1] != num_bases:
            raise ValueError("basis_token must have shape [K, D] or [T, K, D]")
        source, temporal_mean = basis_token[0], basis_token.mean(dim=0)
    else:
        raise ValueError("basis_token must have shape [K, D] or [T, K, D]")
    descriptor = torch.cat((source, temporal_mean), dim=-1)
    descriptor = F.normalize(descriptor, dim=-1)
    return _pca_without_whitening(descriptor, output_dim=16)


def _weighted_kmeans(features: Tensor, support: Tensor, groups: int, iterations: int) -> Tensor:
    """Deterministic weighted farthest-point initialization followed by Lloyd updates."""
    first = int(support.argmax())
    centers = [features[first]]
    min_distance = (features - centers[0]).square().sum(-1)
    for _ in range(1, groups):
        index = int((support * min_distance).argmax())
        centers.append(features[index])
        min_distance = torch.minimum(min_distance, (features - centers[-1]).square().sum(-1))
    centers = torch.stack(centers)
    for _ in range(iterations):
        assignment = torch.cdist(features, centers).argmin(dim=1)
        updated = []
        for group in range(groups):
            member = assignment == group
            if not member.any():
                updated.append(centers[group])
            else:
                updated.append((features[member] * support[member, None]).sum(0) / support[member].sum())
        updated_centers = torch.stack(updated)
        if torch.allclose(centers, updated_centers, atol=1e-6, rtol=0.0):
            centers = updated_centers
            break
        centers = updated_centers
    return torch.cdist(features, centers).argmin(dim=1)


def _weighted_sse(features: Tensor, assignment: Tensor, support: Tensor) -> Tensor:
    total = features.new_zeros(())
    for group in assignment.unique(sorted=True):
        member = assignment == group
        weight = support[member]
        center = (features[member] * weight[:, None]).sum(0) / weight.sum().clamp_min(1e-8)
        total = total + (weight * (features[member] - center).square().sum(-1)).sum()
    return total


@dataclass(frozen=True)
class BasisGroups:
    """Frozen grouping of the trajectory bases and point-to-group weights."""

    assignment: Tensor  # [K], values in [0, G)
    point_group_weight: Tensor  # [N, G], rows sum to one


@torch.no_grad()
def group_trajectory_bases(
    basis_rotation_6d: Tensor,
    basis_translation: Tensor,
    interpolation_weight: Tensor,
    dynamic_support: Tensor,
    basis_token: Tensor,
    num_groups: int = 32,
    iterations: int = 50,
) -> BasisGroups:
    """Cluster frozen bases with motion and frozen-token descriptors.

    This is the one-time trajectory-basis grouping described in the paper.  The motion descriptor concatenates
    source-relative rotation matrices and translations, separately divided by
    their global standard deviations.  A 16D PCA token descriptor is considered
    at the paper's fixed candidate semantic weights.  `interpolation_weight` is
    the fixed sparse matrix a[i,k]; only dynamic Gaussians contribute support.
    No reconstruction gradient reaches this routine.
    """
    if basis_rotation_6d.ndim != 3 or basis_rotation_6d.shape[-1] != 6:
        raise ValueError("basis_rotation_6d must have shape [T, K, 6]")
    if basis_translation.shape != (*basis_rotation_6d.shape[:2], 3):
        raise ValueError("basis_translation must have shape [T, K, 3]")
    if interpolation_weight.shape[1] != basis_rotation_6d.shape[1]:
        raise ValueError("interpolation_weight must have shape [N, K]")
    if dynamic_support.shape != (interpolation_weight.shape[0],):
        raise ValueError("dynamic_support must have shape [N]")
    if num_groups < 1:
        raise ValueError("num_groups must be positive")
    if iterations < 1:
        raise ValueError("iterations must be positive")
    if (interpolation_weight < 0).any():
        raise ValueError("interpolation_weight must be non-negative")
    if not torch.allclose(
        interpolation_weight.sum(dim=1),
        torch.ones(interpolation_weight.shape[0], device=interpolation_weight.device, dtype=interpolation_weight.dtype),
        atol=1e-5,
        rtol=1e-5,
    ):
        raise ValueError("each interpolation_weight row must sum to one")

    k = basis_rotation_6d.shape[1]
    groups = min(int(num_groups), k)
    raw_support = interpolation_weight[dynamic_support.bool()].sum(0)
    active = raw_support > 0
    if not active.any():
        active = torch.ones_like(active, dtype=torch.bool)
    support = raw_support.clamp_min(1e-8)
    rotation_feature = _source_relative_rotation(basis_rotation_6d).permute(1, 0, 2, 3).reshape(k, -1)
    translation_feature = _source_relative_translation(basis_translation).permute(1, 0, 2).reshape(k, -1)
    motion_feature = torch.cat(
        (_global_standardize(rotation_feature, active), _global_standardize(translation_feature, active)), dim=1
    )
    semantic_feature = _token_descriptor(basis_token, k)
    motion_assignment = _weighted_kmeans(motion_feature, support, groups, iterations)
    motion_sse = _weighted_sse(motion_feature, motion_assignment, support)
    assignment, best_semantic_sse = motion_assignment, None
    for weight in (0.1, 0.25, 0.5, 1.0):
        candidate_feature = torch.cat((motion_feature, weight * semantic_feature), dim=1)
        candidate = _weighted_kmeans(candidate_feature, support, groups, iterations)
        if _weighted_sse(motion_feature, candidate, support) > 1.1 * motion_sse:
            continue
        semantic_sse = _weighted_sse(semantic_feature, candidate, support)
        if best_semantic_sse is None or semantic_sse < best_semantic_sse:
            assignment, best_semantic_sse = candidate, semantic_sse
    point_group_weight = interpolation_weight.new_zeros(interpolation_weight.shape[0], groups)
    point_group_weight.scatter_add_(1, assignment[None].expand(interpolation_weight.shape[0], -1), interpolation_weight)
    point_group_weight = point_group_weight / point_group_weight.sum(-1, keepdim=True).clamp_min(1e-8)
    return BasisGroups(assignment=assignment, point_group_weight=point_group_weight)


class TrajectoryBasisMotion(nn.Module):
    """Eqs. (5)--(7): frozen trajectory scaffold plus compact corrections."""

    def __init__(
        self,
        reference_center: Tensor,
        basis_rotation_6d: Tensor,
        basis_translation: Tensor,
        point_group_weight: Tensor,
    ) -> None:
        super().__init__()
        if reference_center.ndim != 2 or reference_center.shape[-1] != 3:
            raise ValueError("reference_center must have shape [N, 3]")
        t, k, _ = basis_rotation_6d.shape
        n, groups = point_group_weight.shape
        if n != reference_center.shape[0] or basis_translation.shape != (t, k, 3):
            raise ValueError("incompatible frozen-prior shapes")
        if (point_group_weight < 0).any():
            raise ValueError("point_group_weight must be non-negative")
        if not torch.allclose(
            point_group_weight.sum(dim=1),
            torch.ones(n, device=point_group_weight.device, dtype=point_group_weight.dtype),
            atol=1e-5,
            rtol=1e-5,
        ):
            raise ValueError("each point_group_weight row must sum to one")
        self.register_buffer("reference_center", reference_center.float())
        self.register_buffer("basis_rotation_6d", basis_rotation_6d.float())
        self.register_buffer("basis_translation", basis_translation.float())
        self.register_buffer("point_group_weight", point_group_weight.float())
        # The paper retains the frozen rotations and learns source-relative
        # translations per group plus local non-rigid point residuals.
        self.group_translation = nn.Parameter(torch.zeros(t, groups, 3))
        self.local_residual = nn.Parameter(torch.zeros(t, n, 3))
        self.static_displacement = nn.Parameter(torch.zeros(n, 3))

    @property
    def num_frames(self) -> int:
        return self.basis_rotation_6d.shape[0]

    def decode_prior(self, interpolation_weight: Tensor) -> tuple[Tensor, Tensor]:
        """Decode the fixed per-point transform in Eq. (5)."""
        if interpolation_weight.shape != (self.reference_center.shape[0], self.basis_rotation_6d.shape[1]):
            raise ValueError("interpolation_weight must have shape [N, K]")
        if (interpolation_weight < 0).any():
            raise ValueError("interpolation_weight must be non-negative")
        rotation_6d = torch.einsum("nk,tkr->tnr", interpolation_weight, self.basis_rotation_6d)
        rotation = rotation_6d_to_matrix(rotation_6d)
        translation = torch.einsum("nk,tkc->tnc", interpolation_weight, self.basis_translation)
        return rotation, translation

    def decode(self, interpolation_weight: Tensor, motion_gate: Tensor) -> Tensor:
        """Return static/dynamic/transition centers from Eqs. (7)--(9)."""
        if motion_gate.shape != (self.reference_center.shape[0],):
            raise ValueError("motion_gate must have shape [N]")
        rotation, translation = self.decode_prior(interpolation_weight)
        prior_center = torch.einsum("tnij,nj->tni", rotation, self.reference_center) + translation
        grouped = torch.einsum("ng,tgc->tnc", self.point_group_weight, self.group_translation)
        dynamic = prior_center + grouped + self.local_residual
        static = self.reference_center + self.static_displacement
        gate = motion_gate.clamp(0, 1)[None, :, None]
        return (1.0 - gate) * static[None] + gate * dynamic
