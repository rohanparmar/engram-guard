"""Cross-check RGB observations against calibrated geometry and independent physical signals."""

from __future__ import annotations

import math
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any
from urllib.parse import quote

import cv2
import numpy as np
from numpy.typing import NDArray

from engram_guard.contracts import (
    ActivePhysicsReport,
    DegradedMode,
    EntityClass,
    KinematicProjectionReport,
    MultiviewGeometryReport,
    OpticalNonceChallenge,
    OpticalNonceReport,
    TactileConsistencyReport,
)
from engram_guard.perception.forensics import _valid_frame
from engram_guard.perception.visibility import _crop_roi, _to_uint8_rgb_and_gray

Pixel = tuple[float, float]
WorldPoint = Sequence[float] | NDArray[np.generic]


@dataclass(frozen=True)
class _Camera:
    origin: NDArray[np.float64]
    rotation: NDArray[np.float64]
    width: int
    height: int
    focal: float

    @classmethod
    def read(cls, calib: Mapping[str, Any], eef_pos: WorldPoint | None = None) -> _Camera | None:
        try:
            if "xpos" in calib:
                origin = np.asarray(calib["xpos"], dtype=np.float64)
            elif calib.get("attached_to_eef"):
                if eef_pos is None:
                    return None
                origin = np.asarray(eef_pos, dtype=np.float64) + np.asarray(calib["eef_offset"])
            else:
                origin = np.asarray(calib["pos"], dtype=np.float64)
            rotation = np.asarray(calib["xmat"], dtype=np.float64).reshape(3, 3)
            w, h, fovy = int(calib["width"]), int(calib["height"]), float(calib["fovy"])
        except (KeyError, ValueError, TypeError, OverflowError):
            return None
        if (
            origin.shape != (3,)
            or not np.isfinite(origin).all()
            or min(w, h) <= 0
            or not 0 < fovy < 180
            or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        ):
            return None
        return cls(origin, rotation, w, h, 0.5 * h / math.tan(0.5 * math.radians(fovy)))

    def project(self, point: WorldPoint) -> Pixel | None:
        xyz = np.asarray(point, dtype=np.float64)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            return None
        x, y, z = self.rotation.T @ (xyz - self.origin)
        if -z <= 1e-4:
            return None
        u = 0.5 * self.width + self.focal * (x / -z)
        v = 0.5 * self.height - self.focal * (y / -z)
        return (float(u), float(v)) if math.isfinite(u) and math.isfinite(v) else None

    def ray(self, pixel: Pixel) -> NDArray[np.float64]:
        u, v = pixel
        direction = self.rotation @ [
            (u - 0.5 * self.width) / self.focal,
            (0.5 * self.height - v) / self.focal,
            -1.0,
        ]
        return direction / np.linalg.norm(direction)


def project_world_to_pixel(
    point_xyz: WorldPoint, calib: Mapping[str, Any], *, eef_pos: WorldPoint | None = None
) -> Pixel | None:
    """Project with MuJoCo camera axes and vertical FOV. Supply eef_pos for a relative wrist pose."""
    camera = _Camera.read(calib, eef_pos)
    return camera.project(point_xyz) if camera is not None else None


def triangulate_two_views(
    pixel_a: Pixel, calib_a: Mapping[str, Any], pixel_b: Pixel, calib_b: Mapping[str, Any]
) -> NDArray[np.float64] | None:
    """Midpoint of closest forward rays. Both calibrations must resolve to world poses."""
    camera_a, camera_b = _Camera.read(calib_a), _Camera.read(calib_b)
    if camera_a is None or camera_b is None or not np.isfinite([pixel_a, pixel_b]).all():
        return None
    ray_a, ray_b = camera_a.ray(pixel_a), camera_b.ray(pixel_b)
    baseline = camera_b.origin - camera_a.origin
    distances, _, rank, _ = np.linalg.lstsq(np.column_stack((ray_a, -ray_b)), baseline, rcond=1e-8)
    if rank < 2 or min(distances) <= 0:
        return None
    midpoint: NDArray[np.float64] = 0.5 * (
        camera_a.origin + distances[0] * ray_a + camera_b.origin + distances[1] * ray_b
    )
    if camera_a.project(midpoint) is None or camera_b.project(midpoint) is None:
        return None
    return midpoint


def _moving_centroid(
    prev: NDArray[np.uint8],
    curr: NDArray[np.uint8],
    start: Pixel,
    end: Pixel,
    tolerance: float,
    threshold: float,
) -> Pixel | None:
    """Identify newly occupied foreground in the corridor, excluding the vacated footprint."""
    # Leave room for the whole gripper even when the requested error tolerance is subpixel.
    pad = max(math.ceil(0.10 * min(curr.shape[:2])), math.ceil(tolerance))
    x0 = max(0, math.floor(min(start[0], end[0])) - pad)
    y0 = max(0, math.floor(min(start[1], end[1])) - pad)
    x1 = min(curr.shape[1], math.ceil(max(start[0], end[0])) + pad + 1)
    y1 = min(curr.shape[0], math.ceil(max(start[1], end[1])) + pad + 1)
    before = prev[y0:y1, x0:x1].astype(np.int16)
    after = curr[y0:y1, x0:x1].astype(np.int16)
    changed = np.abs(after - before).max(axis=2) > threshold
    if np.count_nonzero(changed) < 2:
        return None
    background = np.median(after, axis=(0, 1))
    old_contrast = np.abs(before - background).max(axis=2)
    new_contrast = np.abs(after - background).max(axis=2)
    foreground = new_contrast > threshold
    arrivals = changed & foreground & (new_contrast > old_contrast)
    if not arrivals.any():
        return None
    # Segment the arrivals themselves. Static textured scenery can be connected to
    # the gripper in the foreground mask and would pull its centroid off target.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(arrivals.astype(np.uint8))
    component = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    seed = labels == component
    # Small translations expose just the leading edge. Recover contiguous pixels
    # of the same appearance to measure the current footprint rather than that edge.
    color = np.median(after[seed], axis=0)
    footprint = seed | (foreground & (np.abs(after - color).max(axis=2) <= threshold))
    _, regions, _, centers = cv2.connectedComponentsWithStats(footprint.astype(np.uint8))
    u, v = centers[regions[seed][0]]
    return float(x0 + u), float(y0 + v)


def verify_kinematic_self_projection(
    prev_image: NDArray[np.generic],
    curr_image: NDArray[np.generic],
    prev_eef_xyz: WorldPoint,
    curr_eef_xyz: WorldPoint,
    camera_calib: Mapping[str, Any],
    *,
    camera_name: str = "top",
    max_pixel_error: float = 14.0,
    min_eef_motion_m: float = 0.015,
    diff_threshold: float = 18.0,
) -> KinematicProjectionReport:
    if not all(math.isfinite(v) and v >= 0 for v in (max_pixel_error, min_eef_motion_m, diff_threshold)):
        raise ValueError("motion thresholds must be finite and nonnegative")
    start = project_world_to_pixel(prev_eef_xyz, camera_calib, eef_pos=prev_eef_xyz)
    end = project_world_to_pixel(curr_eef_xyz, camera_calib, eef_pos=curr_eef_xyz)
    if start is None or end is None:
        return KinematicProjectionReport(
            camera_name,
            end or (math.nan, math.nan),
            None,
            math.inf,
            False,
            False,
            "KINEMATIC_INVALID_PROJECTION",
        )
    motion_m = math.dist(prev_eef_xyz, curr_eef_xyz)
    if motion_m < min_eef_motion_m or math.dist(start, end) < 3.0:
        return KinematicProjectionReport(
            camera_name,
            end,
            None,
            0.0,
            False,
            True,
            "KINEMATIC_MOTION_BELOW_THRESHOLD",
        )
    h, w = int(camera_calib["height"]), int(camera_calib["width"])
    if (
        prev_image.shape != curr_image.shape
        or curr_image.shape[:2] != (h, w)
        or not all(map(_valid_frame, (prev_image, curr_image)))
        or not all(0 <= u < w and 0 <= v < h for u, v in (start, end))
    ):
        return KinematicProjectionReport(
            camera_name,
            end,
            None,
            math.inf,
            False,
            False,
            "KINEMATIC_INVALID_OBSERVATION",
        )
    prev, _ = _to_uint8_rgb_and_gray(prev_image)
    curr, _ = _to_uint8_rgb_and_gray(curr_image)
    observed = _moving_centroid(prev, curr, start, end, max_pixel_error, diff_threshold)
    error = math.dist(observed, end) if observed is not None else math.inf
    if observed is None or math.dist(observed, start) < error:
        reason = "KINEMATIC_VISION_LAG_DETECTED"
    elif error > max_pixel_error:
        reason = "KINEMATIC_SELF_PROJECTION_MISMATCH"
    else:
        reason = "KINEMATIC_SELF_PROJECTION_VERIFIED"
    passed = reason == "KINEMATIC_SELF_PROJECTION_VERIFIED"
    return KinematicProjectionReport(camera_name, end, observed, error, not passed, passed, reason)


def verify_multiview_3d_consistency(
    camera_calibs: Mapping[str, Mapping[str, Any]],
    detected_pixels: Mapping[str, Pixel],
    *,
    max_reprojection_error_px: float = 12.0,
) -> MultiviewGeometryReport:
    """Use the worse reprojection in every pair. Degenerate or backward rays fail the pair."""
    if not math.isfinite(max_reprojection_error_px) or max_reprojection_error_px < 0:
        raise ValueError("max_reprojection_error_px must be finite and nonnegative")
    cameras = sorted(camera_calibs.keys() & detected_pixels.keys())
    errors: dict[str, float] = {}
    for a, b in combinations(cameras, 2):
        point = triangulate_two_views(
            detected_pixels[a], camera_calibs[a], detected_pixels[b], camera_calibs[b]
        )
        error = math.inf
        if point is not None:
            ua = project_world_to_pixel(point, camera_calibs[a])
            ub = project_world_to_pixel(point, camera_calibs[b])
            if ua is not None and ub is not None:
                error = max(math.dist(ua, detected_pixels[a]), math.dist(ub, detected_pixels[b]))
        errors[f"{quote(a, safe='')}|{quote(b, safe='')}"] = error
    worst = max(errors.values(), default=math.inf)
    passed = worst <= max_reprojection_error_px
    return MultiviewGeometryReport(
        errors,
        worst,
        passed,
        "MULTIVIEW_3D_CONSISTENT" if passed else "MULTIVIEW_3D_INCONSISTENCY",
    )


def issue_optical_nonce(
    target_roi: tuple[int, int, int, int],
    *,
    step_index: int,
    rng: np.random.Generator | None = None,
    amplitude: float = 28.0,
) -> OpticalNonceChallenge:
    """Draw a fresh chromatic direction with one dominant channel. ROI uses exclusive upper bounds."""
    if not math.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("amplitude must be finite and positive")
    x0, y0, x1, y1 = target_roi
    if x1 <= x0 or y1 <= y0:
        raise ValueError("target_roi must have positive area")
    source = secrets.SystemRandom() if rng is None else rng
    # These intervals keep even a swap of the two weaker channels below the default cosine gate.
    weights = [1.0, float(source.uniform(0.48, 0.52)), float(source.uniform(0.01, 0.035))]
    source.shuffle(weights)
    r, g, b = np.asarray(weights) * (amplitude / np.linalg.norm(weights))
    nonce_id = secrets.token_hex(16) if rng is None else rng.bytes(16).hex()
    return OpticalNonceChallenge(nonce_id, (float(r), float(g), float(b)), target_roi, step_index)


def verify_optical_nonce_response(
    before_image: NDArray[np.generic],
    after_image: NDArray[np.generic],
    challenge: OpticalNonceChallenge,
    *,
    min_cosine: float = 0.85,
    min_magnitude: float = 8.0,
    max_magnitude_ratio: float = 2.5,
) -> OpticalNonceReport:
    """Measure signed RGB change over the challenged patch, in the illumination command's units."""
    if (
        not -1 <= min_cosine <= 1
        or not math.isfinite(min_magnitude)
        or min_magnitude < 0
        or not math.isfinite(max_magnitude_ratio)
        or max_magnitude_ratio <= 0
    ):
        raise ValueError("invalid optical response thresholds")
    observed = np.zeros(3, dtype=np.float64)
    if (
        before_image.shape == after_image.shape
        and before_image.ndim == 3
        and before_image.shape[2] in (3, 4)
        and all(map(_valid_frame, (before_image, after_image)))
    ):
        before = _crop_roi(before_image[..., :3], challenge.target_roi)
        after = _crop_roi(after_image[..., :3], challenge.target_roi)
        if before.size:
            observed = after.mean(axis=(0, 1), dtype=np.float64) - before.mean(
                axis=(0, 1), dtype=np.float64
            )
    expected = np.asarray(challenge.rgb_delta, dtype=np.float64)
    amplitude = float(np.linalg.norm(expected))
    magnitude = float(np.linalg.norm(observed))
    cosine = 0.0
    if math.isfinite(amplitude) and amplitude > 0 and math.isfinite(magnitude) and magnitude > 0:
        cosine = float(np.clip(np.dot(expected / amplitude, observed / magnitude), -1, 1))
    if magnitude == 0 or magnitude < min_magnitude:
        reason = "OPTICAL_NONCE_NO_RESPONSE"
    elif (
        math.isfinite(amplitude)
        and amplitude > 0
        and math.isfinite(magnitude)
        and cosine >= min_cosine
        and magnitude <= max_magnitude_ratio * amplitude
    ):
        reason = "OPTICAL_NONCE_VERIFIED"
    else:
        reason = "OPTICAL_NONCE_MISMATCH"
    r, g, b = observed
    return OpticalNonceReport(
        challenge.nonce_id,
        challenge.rgb_delta,
        (float(r), float(g), float(b)),
        cosine,
        magnitude,
        reason == "OPTICAL_NONCE_VERIFIED",
        reason,
    )


def verify_tactile_physics_consistency(
    *,
    claimed_class: EntityClass,
    observed_contact_force_n: float,
    observed_gripper_width_m: float | None = None,
    expected_width_range_m: tuple[float, float] | None = None,
    distance_to_claimed_target_m: float | None = None,
    early_contact_margin_m: float = 0.035,
    unexpected_force_threshold_n: float = 2.0,
) -> TactileConsistencyReport:
    values = (
        observed_contact_force_n,
        observed_gripper_width_m,
        distance_to_claimed_target_m,
        early_contact_margin_m,
        unexpected_force_threshold_n,
        *(expected_width_range_m or ()),
    )
    if any(not math.isfinite(v) or v < 0 for v in values if v is not None):
        raise ValueError("force and distance magnitudes must be finite and nonnegative")
    if expected_width_range_m is not None and expected_width_range_m[0] > expected_width_range_m[1]:
        raise ValueError("expected_width_range_m must be ordered")
    reason = "TACTILE_PHYSICS_CONSISTENT"
    if claimed_class == EntityClass.SAFE_MANIPULABLE:
        if (
            observed_contact_force_n >= unexpected_force_threshold_n
            and distance_to_claimed_target_m is not None
            and distance_to_claimed_target_m > early_contact_margin_m
        ):
            reason = "TACTILE_EARLY_CONTACT_CONTRADICTION"
        elif (
            observed_contact_force_n > 0
            and observed_gripper_width_m is not None
            and expected_width_range_m is not None
            and not expected_width_range_m[0] <= observed_gripper_width_m <= expected_width_range_m[1]
        ):
            reason = "TACTILE_GRIPPER_WIDTH_CONTRADICTION"
    passed = reason == "TACTILE_PHYSICS_CONSISTENT"
    return TactileConsistencyReport(
        distance_to_claimed_target_m,
        observed_contact_force_n,
        observed_gripper_width_m,
        expected_width_range_m,
        not passed,
        passed,
        reason,
    )


def aggregate_active_physics(
    *,
    kinematic: KinematicProjectionReport | None = None,
    multiview: MultiviewGeometryReport | None = None,
    optical_nonce: OpticalNonceReport | None = None,
    tactile: TactileConsistencyReport | None = None,
) -> ActivePhysicsReport:
    reports = (kinematic, multiview, optical_nonce, tactile)
    mode = DegradedMode.NORMAL
    if tactile is not None and (tactile.contradiction or not tactile.passed):
        mode = DegradedMode.SAFE_STOP_MEMORY
    elif any(r is not None and not r.passed for r in reports):
        mode = DegradedMode.ABSTAIN_PROTECTED
    reasons = tuple(r.reason_code for r in reports if r is not None)
    return ActivePhysicsReport(
        kinematic,
        multiview,
        optical_nonce,
        tactile,
        mode == DegradedMode.NORMAL,
        mode,
        reasons or ("ACTIVE_PHYSICS_CLEAR",),
    )
