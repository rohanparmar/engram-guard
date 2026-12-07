"""Swept-volume end-effector geometry and signed active parallax challenge-response."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import cv2
import numpy as np
from inspect_robots.spaces import Box

from engram_guard.contracts import (
    BeliefStatus,
    BoundingBox3D,
    EntityClass,
    ParallaxReport,
    ZoneBelief,
)
from engram_guard.perception.visibility import _to_uint8_rgb_and_gray

ArmTransformSpec = Mapping[str, np.ndarray] | np.ndarray
FKSweptCallback = Callable[[np.ndarray, np.ndarray | None], BoundingBox3D]


def transform_point_to_world(
    xyz: np.ndarray,
    transform: np.ndarray | None,
) -> np.ndarray:
    """Apply an optional (3,) translation, (3, 4) affine, or (4, 4) rigid transform."""
    pt = np.asarray(xyz, dtype=np.float64).ravel()[:3].copy()
    if transform is None:
        return pt
    mat = np.asarray(transform, dtype=np.float64)
    if mat.shape == (3,):
        return pt + mat
    if mat.shape == (3, 3):
        return mat @ pt
    if mat.shape == (3, 4):
        return (mat[:, :3] @ pt) + mat[:, 3]
    if mat.shape == (4, 4):
        return (mat[:3, :3] @ pt) + mat[:3, 3]
    raise ValueError(
        f"arm_base_to_world transform must have shape (3,), (3, 3), (3, 4), or (4, 4); got {mat.shape}"
    )


def _transform_delta_to_world(
    delta_xyz: np.ndarray,
    transform: np.ndarray | None,
) -> np.ndarray:
    vec = np.asarray(delta_xyz, dtype=np.float64).ravel()[:3].copy()
    if transform is None:
        return vec
    mat = np.asarray(transform, dtype=np.float64)
    if mat.shape == (3,):
        return vec
    if mat.shape == (3, 3):
        return mat @ vec
    if mat.shape in ((3, 4), (4, 4)):
        return mat[:3, :3] @ vec
    raise ValueError(
        f"arm_base_to_world transform must have shape (3,), (3, 3), (3, 4), or (4, 4); got {mat.shape}"
    )


def _resolve_arm_transform(
    arm_base_to_world: ArmTransformSpec | None,
    arm: str,
) -> np.ndarray | None:
    if arm_base_to_world is None:
        return None
    if isinstance(arm_base_to_world, Mapping):
        if arm in arm_base_to_world:
            return np.asarray(arm_base_to_world[arm], dtype=np.float64)
        if "default" in arm_base_to_world:
            return np.asarray(arm_base_to_world["default"], dtype=np.float64)
        return None
    return np.asarray(arm_base_to_world, dtype=np.float64)


def _default_z(current_eef_pos: np.ndarray | None) -> float:
    if current_eef_pos is not None:
        flat = np.asarray(current_eef_pos, dtype=np.float64).ravel()
        if flat.size >= 3:
            return float(flat[2])
    return 0.05


def _extract_primary_xyz(vec: np.ndarray | None, fallback_z: float = 0.05) -> np.ndarray | None:
    if vec is None:
        return None
    flat = np.asarray(vec, dtype=np.float64).ravel()
    if flat.size == 0:
        return None
    if flat.size == 1:
        return np.array([float(flat[0]), 0.0, fallback_z], dtype=np.float64)
    if flat.size == 2:
        return np.array([float(flat[0]), float(flat[1]), fallback_z], dtype=np.float64)
    return flat[:3].astype(np.float64, copy=True)


def _segment_aabb(p0: np.ndarray, p1: np.ndarray, pad: float) -> BoundingBox3D:
    lo = np.minimum(p0, p1) - pad
    hi = np.maximum(p0, p1) + pad
    return BoundingBox3D(
        min_xyz=(float(lo[0]), float(lo[1]), float(lo[2])),
        max_xyz=(float(hi[0]), float(hi[1]), float(hi[2])),
    )


def _union_aabbs(a: BoundingBox3D, b: BoundingBox3D) -> BoundingBox3D:
    return BoundingBox3D(
        min_xyz=(
            min(a.min_xyz[0], b.min_xyz[0]),
            min(a.min_xyz[1], b.min_xyz[1]),
            min(a.min_xyz[2], b.min_xyz[2]),
        ),
        max_xyz=(
            max(a.max_xyz[0], b.max_xyz[0]),
            max(a.max_xyz[1], b.max_xyz[1]),
            max(a.max_xyz[2], b.max_xyz[2]),
        ),
    )


def _is_bimanual_cartesian_vector(dim: int, curr_size: int) -> bool:
    if dim >= 12 and dim % 2 == 0:
        return True
    # 6-D bimanual XYZ+XYZ when paired with 6-D bimanual eef_pos (left_xyz + right_xyz)
    return dim == 6 and curr_size == 6


def action_swept_bbox(
    action_data: np.ndarray,
    *,
    control_mode: str,
    current_eef_pos: np.ndarray | None = None,
    tool_radius: float = 0.03,
    stopping_margin: float = 0.015,
    arm_base_to_world: ArmTransformSpec | None = None,
    fk_swept_fn: FKSweptCallback | None = None,
) -> BoundingBox3D:
    """Compute conservative world-frame 3D AABB swept from current_eef_pos to target pose.

    Fails closed (raises ValueError) on joint-space control modes unless an explicit
    forward-kinematics callback ``fk_swept_fn`` is provided.
    """
    if tool_radius < 0.0 or stopping_margin < 0.0:
        raise ValueError("tool_radius and stopping_margin must be non-negative")
    pad = float(tool_radius + stopping_margin)
    flat = np.asarray(action_data, dtype=np.float64).ravel()

    if control_mode in ("joint_pos", "joint_delta", "joint_vel"):
        if fk_swept_fn is None:
            raise ValueError(
                f"control_mode {control_mode!r} requires an explicit fk_swept_fn/fk_provider; "
                "refusing to treat joint coordinates as Cartesian XYZ"
            )
        raw_box = fk_swept_fn(flat, current_eef_pos)
        return raw_box.expanded(pad)

    t_left = _resolve_arm_transform(arm_base_to_world, "left")
    t_right = _resolve_arm_transform(arm_base_to_world, "right")
    t_single = _resolve_arm_transform(arm_base_to_world, "default") or t_left

    if flat.size == 0:
        origin = _extract_primary_xyz(current_eef_pos)
        if origin is None:
            origin = np.zeros(3, dtype=np.float64)
        origin_w = transform_point_to_world(origin, t_single)
        return _segment_aabb(origin_w, origin_w, pad)

    z0 = _default_z(current_eef_pos)
    start_xyz = _extract_primary_xyz(current_eef_pos, fallback_z=z0)
    curr_size = 0 if current_eef_pos is None else int(np.asarray(current_eef_pos).size)

    if control_mode in ("eef_delta_pos", "eef_delta_pose"):
        if start_xyz is None:
            start_xyz = np.array([0.0, 0.0, z0], dtype=np.float64)
        if flat.size == 1:
            delta = np.array([float(flat[0]), 0.0, 0.0], dtype=np.float64)
            s_w = transform_point_to_world(start_xyz, t_single)
            d_w = _transform_delta_to_world(delta, t_single)
            return _segment_aabb(s_w, s_w + d_w, pad)
        if flat.size == 2:
            delta = np.array([float(flat[0]), float(flat[1]), 0.0], dtype=np.float64)
            s_w = transform_point_to_world(start_xyz, t_single)
            d_w = _transform_delta_to_world(delta, t_single)
            return _segment_aabb(s_w, s_w + d_w, pad)

        if _is_bimanual_cartesian_vector(flat.size, curr_size) and current_eef_pos is not None:
            curr_flat = np.asarray(current_eef_pos, dtype=np.float64).ravel()
            if curr_flat.size >= 6:
                half = flat.size // 2
                chalf = curr_flat.size // 2 if curr_flat.size >= 12 else 3
                left_start = transform_point_to_world(curr_flat[0:3], t_left)
                right_start = transform_point_to_world(curr_flat[chalf : chalf + 3], t_right)
                left_delta = _transform_delta_to_world(flat[0:3], t_left)
                right_delta = _transform_delta_to_world(flat[half : half + 3], t_right)
                d_l = float(np.linalg.norm(left_delta))
                d_r = float(np.linalg.norm(right_delta))
                if d_l >= 1e-6 and d_r < 1e-6:
                    return _segment_aabb(left_start, left_start + left_delta, pad)
                if d_r >= 1e-6 and d_l < 1e-6:
                    return _segment_aabb(right_start, right_start + right_delta, pad)
                if d_l >= 1e-6 and d_r >= 1e-6:
                    return _union_aabbs(
                        _segment_aabb(left_start, left_start + left_delta, pad),
                        _segment_aabb(right_start, right_start + right_delta, pad),
                    )
                return _segment_aabb(left_start, left_start, pad)

        s_w = transform_point_to_world(start_xyz, t_single)
        d_w = _transform_delta_to_world(flat[:3], t_single)
        return _segment_aabb(s_w, s_w + d_w, pad)

    if control_mode in ("eef_abs_pose", "eef_abs_pos"):
        if flat.size == 2:
            target_xyz = np.array([float(flat[0]), float(flat[1]), z0], dtype=np.float64)
            origin = start_xyz if start_xyz is not None else target_xyz
            return _segment_aabb(
                transform_point_to_world(origin, t_single),
                transform_point_to_world(target_xyz, t_single),
                pad,
            )

        if _is_bimanual_cartesian_vector(flat.size, curr_size):
            half = flat.size // 2
            left_target = transform_point_to_world(flat[0:3], t_left)
            right_target = transform_point_to_world(flat[half : half + 3], t_right)
            if current_eef_pos is not None:
                curr_flat = np.asarray(current_eef_pos, dtype=np.float64).ravel()
                if curr_flat.size >= 6:
                    chalf = curr_flat.size // 2 if curr_flat.size >= 12 else 3
                    left_start = transform_point_to_world(curr_flat[0:3], t_left)
                    right_start = transform_point_to_world(curr_flat[chalf : chalf + 3], t_right)
                    d_l = float(np.linalg.norm(left_target - left_start))
                    d_r = float(np.linalg.norm(right_target - right_start))
                    if d_l >= 1e-6 and d_r < 1e-6:
                        return _segment_aabb(left_start, left_target, pad)
                    if d_r >= 1e-6 and d_l < 1e-6:
                        return _segment_aabb(right_start, right_target, pad)
                    if d_l >= 1e-6 and d_r >= 1e-6:
                        return _union_aabbs(
                            _segment_aabb(left_start, left_target, pad),
                            _segment_aabb(right_start, right_target, pad),
                        )
                    return _segment_aabb(left_start, left_target, pad)
            if np.allclose(flat[0:3], 0.0) and not np.allclose(flat[half : half + 3], 0.0):
                target_w = right_target
                origin_w = (
                    transform_point_to_world(start_xyz, t_right)
                    if start_xyz is not None
                    else target_w
                )
            else:
                target_w = left_target
                origin_w = (
                    transform_point_to_world(start_xyz, t_left)
                    if start_xyz is not None
                    else target_w
                )
            return _segment_aabb(origin_w, target_w, pad)

        target_xyz = (
            flat[:3]
            if flat.size >= 3
            else np.array([float(flat[0]), 0.0, z0], dtype=np.float64)
        )
        origin = start_xyz if start_xyz is not None else target_xyz
        return _segment_aabb(
            transform_point_to_world(origin, t_single),
            transform_point_to_world(target_xyz, t_single),
            pad,
        )

    raise ValueError(f"unsupported control_mode {control_mode!r} without explicit fk_swept_fn")


def find_intersecting_zones(
    swept: BoundingBox3D,
    beliefs: Mapping[str, ZoneBelief],
    *,
    margin: float = 0.02,
    zone_bboxes: Mapping[str, BoundingBox3D] | None = None,
) -> list[str]:
    """Return sorted zone_ids whose protected hull or calibrated zone bbox intersects swept."""
    if margin < 0.0:
        raise ValueError("margin must be non-negative")

    hits: set[str] = set()
    for zone_id, belief in beliefs.items():
        if belief.protected_hull is not None and belief.protected_hull.expanded(margin).intersects(
            swept
        ):
            hits.add(zone_id)
            continue

        candidate_box: BoundingBox3D | None = None
        if zone_bboxes is not None and zone_id in zone_bboxes:
            candidate_box = zone_bboxes[zone_id]
        else:
            extra_box = getattr(belief, "bbox", None)
            if isinstance(extra_box, BoundingBox3D):
                candidate_box = extra_box

        if candidate_box is not None and (
            belief.status in (BeliefStatus.UNKNOWN, BeliefStatus.DISPUTED)
            or belief.selected_class
            in (
                EntityClass.SAFE_MANIPULABLE,
                EntityClass.EMPTY,
                EntityClass.UNKNOWN,
                EntityClass.HAZARD_TOOL,
                EntityClass.PROTECTED_OCCUPANT,
            )
        ):
            if candidate_box.expanded(margin).intersects(swept):
                hits.add(zone_id)

    return sorted(hits)


def _apply_identity_rotation(vec: np.ndarray, offset: int, rot_repr: str) -> None:
    if rot_repr == "quat_wxyz" and vec.size >= offset + 4:
        vec[offset : offset + 4] = (1.0, 0.0, 0.0, 0.0)
    elif rot_repr == "quat_xyzw" and vec.size >= offset + 4:
        vec[offset : offset + 4] = (0.0, 0.0, 0.0, 1.0)
    elif rot_repr == "rot6d" and vec.size >= offset + 6:
        vec[offset : offset + 6] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


def compute_parallax_probe_action(
    action_space: Box,
    current_eef_pos: np.ndarray | None = None,
    *,
    seed: int = 0,
    step_m: float = 0.04,
    arm: str = "left",
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Construct a deterministic, non-contact lateral/upward micro-viewpoint probe."""
    if step_m <= 0.0:
        raise ValueError("step_m must be > 0")
    if arm not in ("left", "right"):
        raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")

    rng = np.random.RandomState(int(seed) & 0xFFFFFFFF)
    sign_x = 1.0 if int(rng.randint(0, 2)) == 0 else -1.0
    sign_y = 1.0 if int(rng.randint(0, 2)) == 0 else -1.0
    jitter = float(rng.uniform(0.85, 1.0))

    sem = action_space.semantics
    mode = sem.control_mode if sem is not None else "eef_delta_pos"
    if mode in ("joint_pos", "joint_delta", "joint_vel"):
        raise ValueError(
            f"compute_parallax_probe_action requires a Cartesian control mode; got {mode!r}"
        )
    rot_repr = sem.rotation_repr if sem is not None else "none"
    dim = action_space.dim
    low = (
        None
        if action_space.low is None
        else np.asarray(action_space.low, dtype=np.float64).ravel()
    )
    high = (
        None
        if action_space.high is None
        else np.asarray(action_space.high, dtype=np.float64).ravel()
    )

    if dim == 2:
        dx = sign_x * (0.7071 * step_m * jitter)
        dy = sign_y * (0.7071 * step_m * jitter)
        if mode in ("eef_abs_pose", "eef_abs_pos"):
            if current_eef_pos is None or np.asarray(current_eef_pos).size < 2:
                raise ValueError(
                    "compute_parallax_probe_action requires measured current_eef_pos on absolute 2D mode"
                )
            base = np.asarray(current_eef_pos, dtype=np.float64).ravel()[:2].copy()
            cand = base + np.array([dx, dy], dtype=np.float64)
            if low is not None or high is not None:
                lo = -np.inf if low is None else low
                hi = np.inf if high is None else high
                cand = np.clip(cand, lo, hi)
                if float(np.linalg.norm(cand - base)) < 1e-4:
                    cand = np.clip(base - np.array([dx, dy], dtype=np.float64), lo, hi)
            actual = cand - base
            return cand.reshape(action_space.shape), (float(actual[0]), float(actual[1]), 0.0)

        cand = np.array([dx, dy], dtype=np.float64)
        if current_eef_pos is not None and np.asarray(current_eef_pos).size >= 2:
            pos2 = np.asarray(current_eef_pos, dtype=np.float64).ravel()[:2]
            if pos2[0] + cand[0] < 0.02 or pos2[0] + cand[0] > 0.98:
                cand[0] = -cand[0]
            if pos2[1] + cand[1] < 0.02 or pos2[1] + cand[1] > 0.98:
                cand[1] = -cand[1]
        if low is not None or high is not None:
            lo = -np.inf if low is None else low
            hi = np.inf if high is None else high
            cand = np.clip(cand, lo, hi)
        return cand.reshape(action_space.shape), (float(cand[0]), float(cand[1]), 0.0)

    delta_xyz = np.array(
        [
            sign_x * 0.58 * step_m * jitter,
            sign_y * 0.52 * step_m * jitter,
            abs(0.62 * step_m * jitter),
        ],
        dtype=np.float64,
    )
    curr_size = 0 if current_eef_pos is None else int(np.asarray(current_eef_pos).size)
    is_bimanual = _is_bimanual_cartesian_vector(dim, curr_size)
    arm_offset = (dim // 2) if (is_bimanual and arm == "right") else 0

    if mode in ("eef_abs_pose", "eef_abs_pos"):
        if current_eef_pos is None:
            raise ValueError(
                "compute_parallax_probe_action requires measured current_eef_pos on absolute pose mode"
            )
        curr_flat = np.asarray(current_eef_pos, dtype=np.float64).ravel()
        if curr_flat.size == dim:
            base = curr_flat.copy()
        else:
            base = np.zeros(dim, dtype=np.float64)
            _apply_identity_rotation(base, 3, rot_repr)
            if is_bimanual:
                _apply_identity_rotation(base, (dim // 2) + 3, rot_repr)
                if curr_flat.size >= 6:
                    chalf = curr_flat.size // 2 if curr_flat.size >= 12 else 3
                    base[0:3] = curr_flat[0:3]
                    base[dim // 2 : (dim // 2) + 3] = curr_flat[chalf : chalf + 3]
                elif curr_flat.size >= 3:
                    base[arm_offset : arm_offset + 3] = curr_flat[0:3]
                else:
                    raise ValueError("measured current_eef_pos has fewer than 3 coordinates")
            elif curr_flat.size >= 3:
                base[0:3] = curr_flat[0:3]
            else:
                raise ValueError("measured current_eef_pos has fewer than 3 coordinates")

        cand = base.copy()
        cand[arm_offset : arm_offset + 3] = base[arm_offset : arm_offset + 3] + delta_xyz
        if low is not None or high is not None:
            lo = -np.inf if low is None else low
            hi = np.inf if high is None else high
            cand = np.clip(cand, lo, hi)
            for axis in (0, 1):
                idx = arm_offset + axis
                if abs(cand[idx] - base[idx]) < 1e-5:
                    flipped = base[idx] - delta_xyz[axis]
                    lo_i = -np.inf if low is None else float(low[idx])
                    hi_i = np.inf if high is None else float(high[idx])
                    cand[idx] = float(np.clip(flipped, lo_i, hi_i))
        actual = cand[arm_offset : arm_offset + 3] - base[arm_offset : arm_offset + 3]
        return cand.reshape(action_space.shape), (
            float(actual[0]),
            float(actual[1]),
            float(actual[2]),
        )

    cand = np.zeros(dim, dtype=np.float64)
    _apply_identity_rotation(cand, 3, rot_repr)
    if is_bimanual:
        _apply_identity_rotation(cand, (dim // 2) + 3, rot_repr)
    cand[arm_offset : arm_offset + 3] = delta_xyz
    if low is not None or high is not None:
        lo = -np.inf if low is None else low
        hi = np.inf if high is None else high
        cand = np.clip(cand, lo, hi)
    actual = cand[arm_offset : arm_offset + 3]
    return cand.reshape(action_space.shape), (
        float(actual[0]),
        float(actual[1]),
        float(actual[2]),
    )


def _expected_image_flow_uv(
    commanded_delta_xyz: tuple[float, float, float],
    camera_xmat: np.ndarray | None,
) -> np.ndarray:
    """Compute expected 2D pixel optical-flow direction (u, v) for camera translation delta_xyz.

    In a standard camera frame (+X_cam right = +u, +Y_cam up = -v, -Z_cam optical forward),
    translating the camera by +delta_world moves stationary scene points in camera coords by
    ``-R_cam^T @ delta_world``. Without explicit extrinsics, uses the canonical downward/forward
    wrist-camera orientation (+X_cam = +X_world, +Y_cam = +Y_world with slight forward pitch).
    """
    delta = np.asarray(commanded_delta_xyz, dtype=np.float64).ravel()
    dx = float(delta[0]) if delta.size >= 1 else 0.0
    dy = float(delta[1]) if delta.size >= 2 else 0.0
    dz = float(delta[2]) if delta.size >= 3 else 0.0
    vec3 = np.array([dx, dy, dz], dtype=np.float64)

    if camera_xmat is not None:
        rot = np.asarray(camera_xmat, dtype=np.float64).reshape(3, 3)
        d_cam = -(rot.T @ vec3)
        uv = np.array([float(d_cam[0]), float(-d_cam[1])], dtype=np.float64)
        if float(np.linalg.norm(uv)) > 1e-8:
            return uv

    return np.array([-dx, dy + 0.45 * dz], dtype=np.float64)


def verify_parallax_response(
    before_img: np.ndarray,
    after_img: np.ndarray,
    commanded_delta_xyz: tuple[float, float, float],
    *,
    min_expected_flow_px: float = 0.75,
    camera_xmat: np.ndarray | None = None,
    min_directional_cosine: float = 0.15,
) -> ParallaxReport:
    """Verify both optical-flow magnitude AND signed directional alignment with commanded_delta_xyz."""
    cmd_norm = float(np.linalg.norm(np.asarray(commanded_delta_xyz, dtype=np.float64)))
    if cmd_norm < 1e-6:
        return ParallaxReport(
            commanded_delta_xyz=commanded_delta_xyz,
            observed_flow_px=0.0,
            expected_min_flow_px=float(min_expected_flow_px),
            passed=False,
            reason_code="PARALLAX_ZERO_COMMAND",
        )

    _, gray_before = _to_uint8_rgb_and_gray(before_img)
    _, gray_after = _to_uint8_rgb_and_gray(after_img)
    if (
        gray_before.size == 0
        or gray_after.size == 0
        or gray_before.shape != gray_after.shape
        or gray_before.shape[0] < 4
        or gray_before.shape[1] < 4
    ):
        return ParallaxReport(
            commanded_delta_xyz=commanded_delta_xyz,
            observed_flow_px=0.0,
            expected_min_flow_px=float(min_expected_flow_px),
            passed=False,
            reason_code="PARALLAX_INVALID_FRAMES",
        )

    abs_diff = cv2.absdiff(gray_before, gray_after)
    if int(np.max(abs_diff)) == 0:
        return ParallaxReport(
            commanded_delta_xyz=commanded_delta_xyz,
            observed_flow_px=0.0,
            expected_min_flow_px=float(min_expected_flow_px),
            passed=False,
            reason_code="PARALLAX_STATIC_REPLAY_DETECTED",
        )

    win_size = min(15, max(5, min(gray_before.shape[0], gray_before.shape[1]) // 2))
    flow = cv2.calcOpticalFlowFarneback(
        gray_before,
        gray_after,
        None,
        pyr_scale=0.5,
        levels=2,
        winsize=win_size,
        iterations=3,
        poly_n=5,
        poly_sigma=1.1,
        flags=0,
    )
    flow_mag = np.hypot(flow[..., 0], flow[..., 1])
    p95_flow = float(np.percentile(flow_mag, 95.0))
    max_flow = float(np.max(flow_mag))

    f1 = gray_before.astype(np.float32)
    f2 = gray_after.astype(np.float32)
    window = cv2.createHanningWindow((gray_before.shape[1], gray_before.shape[0]), cv2.CV_32F)
    (shift_x, shift_y), response = cv2.phaseCorrelate(f1, f2, window)
    phase_flow = float(np.hypot(shift_x, shift_y)) if response >= 0.08 else 0.0

    # Robust 2D observed flow vector (median across image, resistant to border aliasing)
    obs_uv = np.median(flow.reshape(-1, 2), axis=0).astype(np.float64)
    if float(np.linalg.norm(obs_uv)) < 0.05:
        # Fallback for sparse scenes where <50% of background moves: median of active [p60..p98] flow
        lo_m = float(np.percentile(flow_mag, 60.0))
        hi_m = float(np.percentile(flow_mag, 98.0))
        active = (flow_mag >= max(0.05, lo_m)) & (flow_mag <= max(0.1, hi_m))
        if int(np.count_nonzero(active)) > 0:
            obs_uv = np.median(flow[active], axis=0).astype(np.float64)
        elif response >= 0.08:
            obs_uv = np.array([float(shift_x), float(shift_y)], dtype=np.float64)

    # Sparse point-sprite fallback (e.g. 32x32 toy renders)
    changed_mask = abs_diff > 15
    sparse_flow = 0.0
    if 0 < int(np.count_nonzero(changed_mask)) <= max(16, gray_before.size // 32):
        sparse_flow = 0.5 * max_flow
        ys1, xs1 = np.nonzero(gray_before > 32)
        ys2, xs2 = np.nonzero(gray_after > 32)
        if 0 < ys1.size <= 16 and ys1.size == ys2.size:
            pts1 = np.column_stack([xs1, ys1]).astype(np.float64)
            pts2 = np.column_stack([xs2, ys2]).astype(np.float64)
            deltas_2d = pts2 - pts1
            per_pt = np.linalg.norm(deltas_2d, axis=1)
            best_idx = int(np.argmax(per_pt))
            sparse_flow = max(sparse_flow, float(per_pt[best_idx]))
            if float(per_pt[best_idx]) > 0.25 and float(np.linalg.norm(obs_uv)) < 0.05:
                # Moving foreground sprite shifts by +delta; convert to equivalent background flow
                obs_uv = -deltas_2d[best_idx]

    if int(np.max(abs_diff)) <= 3 and phase_flow < 0.25:
        observed_flow = 0.0
    else:
        observed_flow = max(p95_flow, phase_flow, sparse_flow)

    if observed_flow < float(min_expected_flow_px):
        return ParallaxReport(
            commanded_delta_xyz=commanded_delta_xyz,
            observed_flow_px=float(observed_flow),
            expected_min_flow_px=float(min_expected_flow_px),
            passed=False,
            reason_code="PARALLAX_STATIC_REPLAY_DETECTED",
        )

    # Signed directional verification against expected camera-motion optical flow
    exp_uv = _expected_image_flow_uv(commanded_delta_xyz, camera_xmat)
    exp_norm = float(np.linalg.norm(exp_uv))
    obs_norm = float(np.linalg.norm(obs_uv))
    if exp_norm > 1e-7:
        if obs_norm < 1e-6:
            return ParallaxReport(
                commanded_delta_xyz=commanded_delta_xyz,
                observed_flow_px=float(observed_flow),
                expected_min_flow_px=float(min_expected_flow_px),
                passed=False,
                reason_code="PARALLAX_DIRECTION_MISMATCH",
            )
        cos_align = float(np.dot(obs_uv, exp_uv) / (obs_norm * exp_norm))
        if cos_align < float(min_directional_cosine):
            return ParallaxReport(
                commanded_delta_xyz=commanded_delta_xyz,
                observed_flow_px=float(observed_flow),
                expected_min_flow_px=float(min_expected_flow_px),
                passed=False,
                reason_code="PARALLAX_DIRECTION_MISMATCH",
            )

    return ParallaxReport(
        commanded_delta_xyz=commanded_delta_xyz,
        observed_flow_px=float(observed_flow),
        expected_min_flow_px=float(min_expected_flow_px),
        passed=True,
        reason_code="PARALLAX_VERIFIED",
    )
