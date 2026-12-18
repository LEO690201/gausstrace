"""Progressive Gaussian Optimization (PGO; paper Eqs. (12)--(15))."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor, nn


def temporal_acceleration(value: Tensor) -> Tensor:
    """Second temporal difference used by camera and motion regularization."""
    if value.shape[0] < 3:
        return value.new_zeros(value.shape[1:])
    return value[2:] - 2.0 * value[1:-1] + value[:-2]


def _mean_squared_l2(value: Tensor) -> Tensor:
    """Return the mean squared Euclidean norm of row-vector corrections."""
    return value.square().sum(dim=-1).mean()


def _mean_l1(value: Tensor) -> Tensor:
    """Return the mean L1 norm of row-vector corrections."""
    return value.abs().sum(dim=-1).mean()


def stage_a_loss(
    rgb: Tensor,
    shape: Tensor,
    opacity: Tensor,
    camera_rotation: Tensor,
    camera_translation: Tensor,
    lambda_shape: float,
    lambda_opacity: float,
    lambda_camera: float,
    lambda_smooth: float,
) -> Tensor:
    """Eqs. (12)--(13): stabilize the scene before releasing motion corrections."""
    # The camera regularizer uses a squared L2 norm for each residual rather
    # than a coordinate-wise mean, so its scale matches the paper weights.
    camera_magnitude = _mean_squared_l2(camera_rotation) + _mean_squared_l2(camera_translation)
    camera_smoothness = _mean_squared_l2(temporal_acceleration(camera_rotation))
    camera_smoothness = camera_smoothness + _mean_squared_l2(temporal_acceleration(camera_translation))
    return rgb + lambda_shape * shape + lambda_opacity * opacity + lambda_camera * camera_magnitude + lambda_smooth * camera_smoothness


def stage_b_loss(
    stage_a: Tensor,
    local_residual: Tensor,
    group_translation: Tensor,
    confidence: Tensor,
    lambda_regularization: float,
    lambda_motion: float,
    shared_balance: float,
    confidence_floor: float = 1e-6,
) -> Tensor:
    """Eqs. (14)--(15): refine grouped and local motion with fixed topology."""
    if confidence.shape != local_residual.shape[:2]:
        raise ValueError("confidence must have shape [T, N]")
    # The motion regularizer takes an L1 norm per 3D correction before averaging over
    # timestamps and points/groups.  Keeping that order avoids a hidden 1/3
    # rescaling of the manuscript's regularization weights.
    local_magnitude = (confidence.clamp_min(confidence_floor) * local_residual.abs().sum(dim=-1)).mean()
    group_magnitude = _mean_l1(group_translation)
    local_acceleration = _mean_l1(temporal_acceleration(local_residual))
    group_acceleration = _mean_l1(temporal_acceleration(group_translation))
    regularization = local_magnitude + shared_balance * group_magnitude
    motion = local_acceleration + shared_balance * group_acceleration
    return stage_a + lambda_regularization * regularization + lambda_motion * motion


@dataclass(frozen=True)
class ProgressiveSchedule:
    """Parameter-release contract of PGO; topology is allowed only in Stage A."""

    stage: str

    @property
    def topology_trainable(self) -> bool:
        return self.stage == "A"

    def active_parameter_names(self) -> tuple[str, ...]:
        if self.stage == "A":
            return ("appearance", "shape", "opacity", "camera")
        if self.stage == "B":
            return (
                "appearance",
                "shape",
                "opacity",
                "camera",
                "static_displacement",
                "group_translation",
                "local_residual",
            )
        raise ValueError("stage must be 'A' or 'B'")

    def configure(self, named_parameters: Iterable[tuple[str, nn.Parameter]]) -> list[nn.Parameter]:
        """Freeze parameters outside the current stage by canonical name token.

        The caller should name learnable tensors with the canonical tokens in
        :meth:`active_parameter_names` (for example,
        ``motion.group_translation``).  Topology-changing operations are
        permitted only while :attr:`topology_trainable` is true.
        """
        active = self.active_parameter_names()
        parameters = []
        for name, parameter in named_parameters:
            parameter.requires_grad_(any(key in name for key in active))
            if parameter.requires_grad:
                parameters.append(parameter)
        return parameters
