"""Core method modules accompanying the GaussTrace paper."""

from .mrtc import (
    MotionRouting,
    compile_tristate_routing,
    dominant_basis_component,
    motion_descriptor,
    project_temporal_controls,
    select_temporal_coreset,
)
from .pgo import ProgressiveSchedule, stage_a_loss, stage_b_loss, temporal_acceleration
from .tbmm import BasisGroups, TrajectoryBasisMotion, group_trajectory_bases, rotation_6d_to_matrix

__all__ = [
    "BasisGroups",
    "MotionRouting",
    "TrajectoryBasisMotion",
    "ProgressiveSchedule",
    "compile_tristate_routing",
    "dominant_basis_component",
    "group_trajectory_bases",
    "motion_descriptor",
    "project_temporal_controls",
    "rotation_6d_to_matrix",
    "select_temporal_coreset",
    "stage_a_loss",
    "stage_b_loss",
    "temporal_acceleration",
]
