"""Optical sharpness, swept-volume geometry, and active parallax verification."""

from .geometry import (
    ArmTransformSpec,
    FKSweptCallback,
    action_swept_bbox,
    compute_parallax_probe_action,
    find_intersecting_zones,
    transform_point_to_world,
    verify_parallax_response,
)
from .visibility import (
    compute_frame_sha256,
    evaluate_visibility,
    laplacian_sharpness,
)

__all__ = [
    "ArmTransformSpec",
    "FKSweptCallback",
    "action_swept_bbox",
    "compute_frame_sha256",
    "compute_parallax_probe_action",
    "evaluate_visibility",
    "find_intersecting_zones",
    "laplacian_sharpness",
    "transform_point_to_world",
    "verify_parallax_response",
]
