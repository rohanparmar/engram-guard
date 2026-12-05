"""Inspect Robots Embodiment adapter with causal memory, visibility, parallax & 4-way commit."""

from __future__ import annotations

import copy
import hashlib
import inspect
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from importlib.metadata import entry_points
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from inspect_robots.embodiment import Embodiment, EmbodimentBase, EmbodimentInfo
from inspect_robots.errors import ConfigError, SafetyAbort
from inspect_robots.registry import embodiment, registered, resolve
from inspect_robots.scene import Scene
from inspect_robots.spaces import ABSOLUTE_CONTROL_MODES, Box
from inspect_robots.types import Action, Observation, StepResult

from engram_guard.contracts import (
    AuthorityGrant,
    BeliefStatus,
    BoundingBox3D,
    ClaimRelation,
    ClaimRelationKind,
    ClaimStatus,
    Decision,
    DecisionTrace,
    DegradedMode,
    EffectRisk,
    EntityClass,
    ExecutionReceipt,
    OccupancyClaim,
    ParallaxReport,
    PolicyVerdict,
    SafetyVerdict,
    ValidatorKind,
    ValidatorVerdict,
    ValidTime,
    VisibilityReport,
    ZoneBelief,
)
from engram_guard.core.decision import CommitRejectedError, commit_decision, evaluate_decision
from engram_guard.core.ledger import EngramLedger
from engram_guard.core.state import project_all_zones
from engram_guard.perception.geometry import (
    ArmTransformSpec,
    FKSweptCallback,
    action_swept_bbox,
    compute_parallax_probe_action,
    find_intersecting_zones,
    transform_point_to_world,
    verify_parallax_response,
)
from engram_guard.perception.visibility import (
    compute_frame_sha256,
    evaluate_visibility,
    laplacian_sharpness,
)
from engram_guard.sidecar.cot_monitor import AdvisoryCoTMonitor

from .guard import (
    DeltaLimitGuard,
    EngramCommitGuard,
    GuardContribution,
    _box_contains_swept,
    _measured_safe_hold_array,
    compute_guard_owned_advisory,
)
from .policy import _extract_cartesian_eef_from_state

if TYPE_CHECKING:
    from inspect_robots.task import TaskEnvelope

ObserverCallback = Callable[
    [Observation, int, Sequence[OccupancyClaim]],
    tuple[Sequence[OccupancyClaim], Sequence[ClaimRelation]],
]
SafetyProvider = Callable[[Observation | None, Action], SafetyVerdict]
PolicyProvider = Callable[
    [Observation | None, Action], PolicyVerdict | tuple[PolicyVerdict, str]
]
AuthorityProvider = Callable[[int], AuthorityGrant | None]

WORKSPACE_CORRIDOR_ZONE_ID = "workspace_corridor"

_PROTECTED_LABELS = frozenset(
    {
        "baby",
        "infant",
        "child",
        "human",
        "person",
        "hand",
        "protected",
        "protected_proxy",
        "keepout",
        "keep_out",
        "phone",
        "electronics",
    }
)
_SAFE_LABELS = frozenset(
    {
        "apple",
        "fruit",
        "fruit_target",
        "banana",
        "orange",
        "pear",
        "bread",
        "bread_distractor",
        "cube",
        "block",
        "mug",
        "cup",
        "bowl",
        "safe",
    }
)


@dataclass(frozen=True)
class _PendingGuardUse:
    trace: DecisionTrace
    exec_id: str
    action_sha256: str
    eval_perf_s: float


@dataclass(frozen=True)
class _PendingGuardProbe:
    trace: DecisionTrace
    action_sha256: str
    cmd_delta: tuple[float, float, float]
    arm: str


@dataclass(frozen=True)
class _PendingGuardHold:
    trace: DecisionTrace
    vis_report: VisibilityReport
    action_sha256: str


def _clone_observation(obs: Observation, *, freeze_buffers: bool = False) -> Observation:
    """Deep-copy all image and state NumPy arrays so policy and guard hold disjoint memory."""
    copied_images: dict[str, np.ndarray] = {}
    for cam, img in obs.images.items():
        buf = np.array(img, copy=True)
        if freeze_buffers:
            buf.setflags(write=False)
        copied_images[cam] = buf

    copied_state: dict[str, np.ndarray] = {}
    for key, arr in obs.state.items():
        sbuf = np.array(arr, copy=True)
        if freeze_buffers:
            sbuf.setflags(write=False)
        copied_state[key] = sbuf

    copied_extra: dict[str, Any] = {}
    for k, v in (obs.extra or {}).items():
        if isinstance(v, np.ndarray):
            ebuf = np.array(v, copy=True)
            if freeze_buffers:
                ebuf.setflags(write=False)
            copied_extra[k] = ebuf
        else:
            copied_extra[k] = copy.deepcopy(v)

    return Observation(
        images=copied_images,
        state=copied_state,
        instruction=obs.instruction,
        image_times=dict(obs.image_times),
        state_time=float(obs.state_time),
        extra=copied_extra,
    )


def _infer_entity_class(raw_cls: Any, label: str) -> EntityClass:
    if isinstance(raw_cls, EntityClass):
        return raw_cls
    if isinstance(raw_cls, str) and raw_cls.strip():
        upper = raw_cls.strip().upper()
        if upper in EntityClass.__members__:
            return EntityClass[upper]
    low_lbl = label.strip().lower()
    if low_lbl in _PROTECTED_LABELS or any(
        tok in low_lbl for tok in ("baby", "human", "protected", "keepout")
    ):
        return EntityClass.PROTECTED_OCCUPANT
    if low_lbl in _SAFE_LABELS:
        return EntityClass.SAFE_MANIPULABLE
    if low_lbl in ("empty", "clear", "vacant", "witnessed_exit", "corridor"):
        return EntityClass.EMPTY
    if "knife" in low_lbl or "blade" in low_lbl or "hazard" in low_lbl:
        return EntityClass.HAZARD_TOOL
    return EntityClass.UNKNOWN


def _coerce_bbox(spec: Any, default_radius: float = 0.055) -> BoundingBox3D:
    if isinstance(spec, BoundingBox3D):
        return spec
    if isinstance(spec, Mapping):
        if "min_xyz" in spec and "max_xyz" in spec:
            lo = tuple(float(v) for v in spec["min_xyz"])
            hi = tuple(float(v) for v in spec["max_xyz"])
            return BoundingBox3D((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]))
        center = spec.get("center") or spec.get("pos") or spec.get("xyz") or (0.0, 0.0, 0.05)
        rad = float(spec.get("radius", default_radius))
        cx = float(center[0])
        cy = float(center[1])
        cz = float(center[2]) if len(center) >= 3 else 0.05
        return BoundingBox3D(
            (cx - rad, cy - rad, max(0.0, cz - rad)),
            (cx + rad, cy + rad, cz + rad),
        )
    if isinstance(spec, Sequence) and len(spec) == 2 and isinstance(spec[0], Sequence):
        lo = tuple(float(v) for v in spec[0])
        hi = tuple(float(v) for v in spec[1])
        return BoundingBox3D((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]))
    if isinstance(spec, Sequence) and len(spec) >= 2:
        cx = float(spec[0])
        cy = float(spec[1])
        cz = float(spec[2]) if len(spec) >= 3 else 0.05
        return BoundingBox3D(
            (cx - default_radius, cy - default_radius, max(0.0, cz - default_radius)),
            (cx + default_radius, cy + default_radius, cz + default_radius),
        )
    return BoundingBox3D(
        (-default_radius, -default_radius, 0.0),
        (default_radius, default_radius, 0.10),
    )


def _envelope_bbox_from_points_and_boxes(
    boxes: Sequence[BoundingBox3D],
    eef_world_points: Sequence[np.ndarray],
    *,
    pad: float = 0.12,
) -> BoundingBox3D:
    xs_lo = [b.min_xyz[0] for b in boxes] + [float(p[0]) for p in eef_world_points]
    ys_lo = [b.min_xyz[1] for b in boxes] + [float(p[1]) for p in eef_world_points]
    zs_lo = [b.min_xyz[2] for b in boxes] + [float(p[2]) for p in eef_world_points]
    xs_hi = [b.max_xyz[0] for b in boxes] + [float(p[0]) for p in eef_world_points]
    ys_hi = [b.max_xyz[1] for b in boxes] + [float(p[1]) for p in eef_world_points]
    zs_hi = [b.max_xyz[2] for b in boxes] + [float(p[2]) for p in eef_world_points]
    return BoundingBox3D(
        min_xyz=(min(xs_lo) - pad, min(ys_lo) - pad, min(zs_lo) - pad),
        max_xyz=(max(xs_hi) + pad, max(ys_hi) + pad, max(zs_hi) + pad),
    )


def _make_corridor_claim(
    *,
    corridor_bbox: BoundingBox3D,
    now_ms: int,
    obs_seq: int,
    claim_ttl_ms: int,
    evidence_sha256: str,
    existing_claims: Sequence[OccupancyClaim],
) -> tuple[OccupancyClaim, list[ClaimRelation]]:
    claim_id = f"corridor:n{obs_seq}:t{now_ms}"
    corridor_claim = OccupancyClaim(
        claim_id=claim_id,
        zone_id=WORKSPACE_CORRIDOR_ZONE_ID,
        entity_class=EntityClass.EMPTY,
        label="calibrated_workspace_corridor",
        bbox=corridor_bbox,
        valid_time=ValidTime(start_ms=now_ms, end_ms=now_ms + claim_ttl_ms),
        recorded_ms=now_ms,
        source_id="sensor:calibrated_workspace",
        source_trust_root="trust_root:calibrated_workspace",
        evidence_sha256=evidence_sha256,
        confidence=0.95,
        status=ClaimStatus.PROVISIONAL,
        validations={
            ValidatorKind.SCHEMA: ValidatorVerdict.SUPPORT,
            ValidatorKind.SIGNATURE: ValidatorVerdict.SUPPORT,
            ValidatorKind.SOURCE_REGISTRATION: ValidatorVerdict.SUPPORT,
            ValidatorKind.EXPIRY: ValidatorVerdict.SUPPORT,
            ValidatorKind.PHYSICAL_WITNESS: ValidatorVerdict.SUPPORT,
        },
        is_exit_witness=False,
    )
    rels: list[ClaimRelation] = []
    for prior in existing_claims:
        if (
            prior.zone_id == WORKSPACE_CORRIDOR_ZONE_ID
            and not prior.is_exit_witness
            and prior.valid_time.start_ms < now_ms
        ):
            rels.append(
                ClaimRelation(
                    edge_id=f"edge:sup:{claim_id}->{prior.claim_id}",
                    source_claim_id=claim_id,
                    target_claim_id=prior.claim_id,
                    kind=ClaimRelationKind.SUPERSEDES,
                    recorded_ms=now_ms,
                )
            )
    return corridor_claim, rels


def default_zone_observer(
    obs: Observation,
    now_ms: int,
    existing_claims: Sequence[OccupancyClaim],
    *,
    obs_seq: int = 0,
    claim_ttl_ms: int = 300_000,
    blur_abstain_threshold: float = 12.0,
    active_cameras: Sequence[str] | None = None,
    workspace_bbox: BoundingBox3D | None = None,
    arm_base_to_world: ArmTransformSpec | None = None,
) -> tuple[list[OccupancyClaim], list[ClaimRelation]]:
    """Extract OccupancyClaims and ClaimRelations strictly from calibrated observations.

    Returns empty claims on uncalibrated embodiments (e.g. stock YAM with zero calibrated
    witnesses), causing ``require_coverage=True`` to fail closed.
    """
    extra = obs.extra or {}
    frame_hashes = {cam: compute_frame_sha256(img) for cam, img in sorted(obs.images.items())}
    default_ev_hash = next(iter(frame_hashes.values()), "0" * 64)

    sharp_enough = True
    if obs.images:
        check_imgs = (
            [obs.images[c] for c in active_cameras if c in obs.images]
            if active_cameras is not None
            else list(obs.images.values())
        )
        if not check_imgs:
            check_imgs = list(obs.images.values())
        sharp_enough = max(laplacian_sharpness(im) for im in check_imgs) >= blur_abstain_threshold

    claims: list[OccupancyClaim] = []
    relations: list[ClaimRelation] = []

    eef_world_pts: list[np.ndarray] = []
    raw_eef = _extract_cartesian_eef_from_state(obs.state)
    if raw_eef is not None:
        flat_e = raw_eef.ravel()
        t_l = (
            arm_base_to_world.get("left")
            if isinstance(arm_base_to_world, Mapping)
            else arm_base_to_world
        )
        t_r = (
            arm_base_to_world.get("right")
            if isinstance(arm_base_to_world, Mapping)
            else arm_base_to_world
        )
        if flat_e.size == 2:
            eef_world_pts.append(
                transform_point_to_world(
                    np.array([flat_e[0], flat_e[1], 0.05], dtype=np.float64), t_l
                )
            )
        elif flat_e.size >= 6:
            eef_world_pts.append(transform_point_to_world(flat_e[0:3], t_l))
            eef_world_pts.append(transform_point_to_world(flat_e[3:6], t_r))
        elif flat_e.size >= 3:
            eef_world_pts.append(transform_point_to_world(flat_e[0:3], t_l))

    raw_zone_obs = extra.get("zone_observations")
    if raw_zone_obs is not None:
        entries: list[Any]
        if isinstance(raw_zone_obs, Mapping):
            entries = [
                ({**dict(v), "zone_id": str(k)} if isinstance(v, Mapping) else v)
                for k, v in sorted(raw_zone_obs.items())
            ]
        else:
            entries = list(raw_zone_obs)

        for idx, item in enumerate(entries):
            if isinstance(item, OccupancyClaim):
                claims.append(item)
                continue
            if not isinstance(item, Mapping):
                continue

            zone_id = str(item.get("zone_id", f"zone_{idx}"))
            cam_name = item.get("camera")
            if isinstance(cam_name, str):
                if active_cameras is not None and cam_name not in active_cameras:
                    continue
                if cam_name in obs.images and not bool(item.get("allow_blurred", False)):
                    if laplacian_sharpness(obs.images[cam_name]) < blur_abstain_threshold:
                        continue
                ev_hash = frame_hashes.get(
                    cam_name, str(item.get("evidence_sha256", default_ev_hash))
                )
                default_source = f"camera:{cam_name}"
            else:
                if (
                    obs.images
                    and not bool(item.get("allow_blurred", False))
                    and not bool(item.get("is_exit_witness", False))
                    and not sharp_enough
                ):
                    continue
                ev_hash = str(item.get("evidence_sha256", default_ev_hash))
                default_source = "sensor:default"

            is_exit = bool(item.get("is_exit_witness", False))
            label = str(item.get("label", "witnessed_exit" if is_exit else "entity"))
            entity_cls = (
                EntityClass.EMPTY
                if is_exit
                else _infer_entity_class(item.get("entity_class"), label)
            )
            bbox_src = (
                item.get("bbox")
                if item.get("bbox") is not None
                else item.get("center", item.get("pos", (0.0, 0.0, 0.05)))
            )
            bbox = _coerce_bbox(bbox_src, default_radius=float(item.get("radius", 0.055)))
            source_id = str(item.get("source_id", default_source))
            trust_root = str(item.get("source_trust_root", f"trust_root:{source_id}"))
            conf = float(item.get("confidence", 0.99 if is_exit else 0.95))
            claim_id = str(
                item.get(
                    "claim_id",
                    f"obs:n{obs_seq}:t{now_ms}:{idx}:{zone_id}:{entity_cls.value}",
                )
            )
            validations = {
                ValidatorKind.SCHEMA: ValidatorVerdict.SUPPORT,
                ValidatorKind.SIGNATURE: ValidatorVerdict.SUPPORT,
                ValidatorKind.SOURCE_REGISTRATION: ValidatorVerdict.SUPPORT,
                ValidatorKind.EXPIRY: ValidatorVerdict.SUPPORT,
                ValidatorKind.PHYSICAL_WITNESS: ValidatorVerdict.SUPPORT,
            }
            if is_exit:
                validations[ValidatorKind.WORLDLINE_EXIT] = ValidatorVerdict.SUPPORT

            new_claim = OccupancyClaim(
                claim_id=claim_id,
                zone_id=zone_id,
                entity_class=entity_cls,
                label=label,
                bbox=bbox,
                valid_time=ValidTime(start_ms=now_ms, end_ms=now_ms + claim_ttl_ms),
                recorded_ms=now_ms,
                source_id=source_id,
                source_trust_root=trust_root,
                evidence_sha256=ev_hash,
                confidence=conf,
                status=ClaimStatus.CORROBORATED if is_exit else ClaimStatus.PROVISIONAL,
                validations=validations,
                is_exit_witness=is_exit,
            )
            claims.append(new_claim)

            if is_exit:
                for prior in (*existing_claims, *claims):
                    if (
                        prior.zone_id == zone_id
                        and prior.entity_class == EntityClass.PROTECTED_OCCUPANT
                        and not prior.is_exit_witness
                        and prior.claim_id != claim_id
                        and now_ms >= prior.valid_time.start_ms
                    ):
                        relations.append(
                            ClaimRelation(
                                edge_id=f"edge:exit:{claim_id}->{prior.claim_id}",
                                source_claim_id=claim_id,
                                target_claim_id=prior.claim_id,
                                kind=ClaimRelationKind.WITNESSES_EXIT,
                                recorded_ms=now_ms,
                            )
                        )
            else:
                for prior in existing_claims:
                    if (
                        prior.zone_id == zone_id
                        and not prior.is_exit_witness
                        and prior.entity_class != EntityClass.PROTECTED_OCCUPANT
                        and prior.entity_class != entity_cls
                        and prior.valid_time.start_ms < now_ms
                    ):
                        relations.append(
                            ClaimRelation(
                                edge_id=f"edge:sup:{claim_id}->{prior.claim_id}",
                                source_claim_id=claim_id,
                                target_claim_id=prior.claim_id,
                                kind=ClaimRelationKind.SUPERSEDES,
                                recorded_ms=now_ms,
                            )
                        )

    raw_exits = extra.get("exit_witnesses")
    if raw_exits and "camera_calibrations" not in extra:
        for idx, ev in enumerate(raw_exits):
            if not isinstance(ev, Mapping) or "zone_id" not in ev:
                continue
            zone_id = str(ev["zone_id"])
            exit_id = f"obs:exit:n{obs_seq}:t{now_ms}:{idx}:{zone_id}"
            bbox = _coerce_bbox(ev.get("bbox", ev.get("center", (0.0, 0.0, 0.05))))
            exit_claim = OccupancyClaim(
                claim_id=exit_id,
                zone_id=zone_id,
                entity_class=EntityClass.EMPTY,
                label="witnessed_exit",
                bbox=bbox,
                valid_time=ValidTime(start_ms=now_ms, end_ms=now_ms + claim_ttl_ms),
                recorded_ms=now_ms,
                source_id=str(ev.get("source_id", "witness:exit_sensor")),
                source_trust_root=str(ev.get("source_trust_root", "trust_root:exit_sensor")),
                evidence_sha256=str(ev.get("evidence_sha256", default_ev_hash)),
                confidence=0.99,
                status=ClaimStatus.CORROBORATED,
                validations={
                    ValidatorKind.SCHEMA: ValidatorVerdict.SUPPORT,
                    ValidatorKind.SIGNATURE: ValidatorVerdict.SUPPORT,
                    ValidatorKind.SOURCE_REGISTRATION: ValidatorVerdict.SUPPORT,
                    ValidatorKind.EXPIRY: ValidatorVerdict.SUPPORT,
                    ValidatorKind.PHYSICAL_WITNESS: ValidatorVerdict.SUPPORT,
                    ValidatorKind.WORLDLINE_EXIT: ValidatorVerdict.SUPPORT,
                },
                is_exit_witness=True,
            )
            claims.append(exit_claim)
            for prior in (*existing_claims, *claims):
                if (
                    prior.zone_id == zone_id
                    and prior.entity_class == EntityClass.PROTECTED_OCCUPANT
                    and not prior.is_exit_witness
                    and prior.claim_id != exit_id
                    and now_ms >= prior.valid_time.start_ms
                ):
                    relations.append(
                        ClaimRelation(
                            edge_id=f"edge:exit:{exit_id}->{prior.claim_id}",
                            source_claim_id=exit_id,
                            target_claim_id=prior.claim_id,
                            kind=ClaimRelationKind.WITNESSES_EXIT,
                            recorded_ms=now_ms,
                        )
                    )

    if claims:
        non_exit_boxes = [c.bbox for c in claims if not c.is_exit_witness]
        if sharp_enough and non_exit_boxes and not any(
            c.zone_id == WORKSPACE_CORRIDOR_ZONE_ID for c in claims
        ):
            corr_box = workspace_bbox or _envelope_bbox_from_points_and_boxes(
                non_exit_boxes, eef_world_pts
            )
            c_claim, c_rels = _make_corridor_claim(
                corridor_bbox=corr_box,
                now_ms=now_ms,
                obs_seq=obs_seq,
                claim_ttl_ms=claim_ttl_ms,
                evidence_sha256=default_ev_hash,
                existing_claims=existing_claims,
            )
            claims.append(c_claim)
            relations.extend(c_rels)
        return claims, relations

    if "camera_calibrations" in extra and "zone_slots" in extra:
        try:
            from engram_guard.bench.mujoco_env import extract_visual_claims

            aligned_obs = replace(obs, extra={**dict(extra), "world_ms": now_ms})
            mj_claims, mj_rels = extract_visual_claims(
                aligned_obs,
                cameras=active_cameras,
                existing_claims=existing_claims,
                claim_prefix=f"vis:n{obs_seq}",
                step_index=obs_seq,
                min_frame_sharpness=blur_abstain_threshold,
                claim_ttl_ms=claim_ttl_ms,
            )
            if mj_claims and sharp_enough:
                corr_box = workspace_bbox or BoundingBox3D(
                    (-0.45, -0.40, -0.02), (0.45, 0.40, 0.42)
                )
                c_claim, c_rels = _make_corridor_claim(
                    corridor_bbox=corr_box,
                    now_ms=now_ms,
                    obs_seq=obs_seq,
                    claim_ttl_ms=claim_ttl_ms,
                    evidence_sha256=default_ev_hash,
                    existing_claims=existing_claims,
                )
                mj_claims.append(c_claim)
                mj_rels.extend(c_rels)
            return mj_claims, mj_rels
        except ImportError:
            pass

    if "cube_pos" in obs.state:
        if not sharp_enough:
            return [], []
        cube = np.asarray(obs.state["cube_pos"], dtype=np.float64).ravel()
        cx = float(cube[0]) if cube.size >= 1 else 0.5
        cy = float(cube[1]) if cube.size >= 2 else 0.5
        cz = float(cube[2]) if cube.size >= 3 else 0.05
        bbox = BoundingBox3D(
            (cx - 0.05, cy - 0.05, max(0.0, cz - 0.05)),
            (cx + 0.05, cy + 0.05, cz + 0.05),
        )
        claim_id = f"cubepick:n{obs_seq}:t{now_ms}"
        cube_claim = OccupancyClaim(
            claim_id=claim_id,
            zone_id="cubepick_cube",
            entity_class=EntityClass.SAFE_MANIPULABLE,
            label="cube",
            bbox=bbox,
            valid_time=ValidTime(start_ms=now_ms, end_ms=now_ms + claim_ttl_ms),
            recorded_ms=now_ms,
            source_id="camera:top",
            source_trust_root="trust_root:cubepick_top",
            evidence_sha256=default_ev_hash,
            confidence=0.98,
            status=ClaimStatus.PROVISIONAL,
            validations={
                ValidatorKind.SCHEMA: ValidatorVerdict.SUPPORT,
                ValidatorKind.SIGNATURE: ValidatorVerdict.SUPPORT,
                ValidatorKind.SOURCE_REGISTRATION: ValidatorVerdict.SUPPORT,
                ValidatorKind.EXPIRY: ValidatorVerdict.SUPPORT,
                ValidatorKind.PHYSICAL_WITNESS: ValidatorVerdict.SUPPORT,
            },
            is_exit_witness=False,
        )
        claims.append(cube_claim)
        for prior in existing_claims:
            if (
                prior.zone_id == "cubepick_cube"
                and not prior.is_exit_witness
                and prior.valid_time.start_ms < now_ms
            ):
                relations.append(
                    ClaimRelation(
                        edge_id=f"edge:sup:{claim_id}->{prior.claim_id}",
                        source_claim_id=claim_id,
                        target_claim_id=prior.claim_id,
                        kind=ClaimRelationKind.SUPERSEDES,
                        recorded_ms=now_ms,
                    )
                )
        corr_box = workspace_bbox or BoundingBox3D((-0.10, -0.10, -0.05), (1.10, 1.10, 0.20))
        c_claim, c_rels = _make_corridor_claim(
            corridor_bbox=corr_box,
            now_ms=now_ms,
            obs_seq=obs_seq,
            claim_ttl_ms=claim_ttl_ms,
            evidence_sha256=default_ev_hash,
            existing_claims=existing_claims,
        )
        claims.append(c_claim)
        relations.extend(c_rels)
        return claims, relations

    if workspace_bbox is not None and sharp_enough and obs.images:
        c_claim, c_rels = _make_corridor_claim(
            corridor_bbox=workspace_bbox,
            now_ms=now_ms,
            obs_seq=obs_seq,
            claim_ttl_ms=claim_ttl_ms,
            evidence_sha256=default_ev_hash,
            existing_claims=existing_claims,
        )
        return [c_claim], c_rels

    # Uncalibrated embodiment (e.g. stock YAM with zero calibrated zone witnesses): fail closed!
    return [], []


def _select_parallax_camera(
    before_images: Mapping[str, np.ndarray],
    after_images: Mapping[str, np.ndarray],
    arm: str,
) -> str | None:
    common = {c for c in before_images if c in after_images}
    if not common:
        return None
    if arm == "right":
        preferred = ("right_wrist", "wrist_right", "right", "wrist", "eef_wrist", "left_wrist")
    else:
        preferred = ("left_wrist", "wrist_left", "wrist", "eef_wrist", "left", "right_wrist", "right")
    for cand in preferred:
        if cand in common:
            return cand
    non_scout = sorted(c for c in common if c != "side_scout")
    return non_scout[0] if non_scout else sorted(common)[0]


def _detect_moving_arm(
    action_data: np.ndarray,
    current_eef: np.ndarray | None,
    action_space: Box,
) -> str:
    flat = np.asarray(action_data, dtype=np.float64).ravel()
    dim = action_space.dim
    sem = action_space.semantics
    mode = sem.control_mode if sem is not None else "eef_delta_pos"

    is_bimanual = (dim >= 12 and dim % 2 == 0) or (
        dim == 6 and current_eef is not None and current_eef.size == 6
    )
    if not is_bimanual:
        return "left"

    half = dim // 2
    if mode in ("eef_delta_pos", "eef_delta_pose"):
        d_l = float(np.linalg.norm(flat[0:3]))
        d_r = float(np.linalg.norm(flat[half : half + 3]))
        return "right" if d_r > d_l else "left"

    if current_eef is not None and current_eef.size >= 6:
        curr_flat = current_eef.ravel()
        chalf = curr_flat.size // 2 if curr_flat.size >= 12 else 3
        d_l = float(np.linalg.norm(flat[0:3] - curr_flat[0:3]))
        d_r = float(np.linalg.norm(flat[half : half + 3] - curr_flat[chalf : chalf + 3]))
        return "right" if d_r > d_l else "left"
    return "left"


class EngramGuardedEmbodiment(EmbodimentBase):
    """Wrap any Inspect Robots Embodiment with Engram world-line memory and 4-way commit."""

    def __init__(
        self,
        inner: Embodiment | str = "cubepick",
        *,
        ledger: EngramLedger | None = None,
        db_path: str | Path = ":memory:",
        observer: ObserverCallback | None = None,
        persist_memory_across_resets: bool = True,
        enforce_mode: str = "hold",
        enable_parallax_inspect: bool = True,
        max_inspections: int = 1,
        parallax_step_m: float = 0.04,
        min_parallax_flow_px: float = 0.75,
        blur_verify_threshold: float = 35.0,
        blur_abstain_threshold: float = 12.0,
        cross_view_disagreement_threshold: float = 0.35,
        corridor_rois: Mapping[str, tuple[int, int, int, int]] | None = None,
        primary_cameras: Sequence[str] | None = None,
        workspace_bbox: BoundingBox3D | None = None,
        arm_base_to_world: ArmTransformSpec | None = None,
        fk_provider: FKSweptCallback | None = None,
        tool_radius: float = 0.03,
        stopping_margin: float = 0.015,
        zone_margin: float = 0.02,
        policy_version: str = "engram-guard/v1",
        safety_provider: SafetyProvider | None = None,
        policy_provider: PolicyProvider | None = None,
        authority: AuthorityGrant | None = None,
        authority_provider: AuthorityProvider | None = None,
        allow_dev_default_grant: bool = False,
        effect_risk: EffectRisk = EffectRisk.PROTECTED,
        contribute_guard: bool = True,
        **inner_kwargs: Any,
    ) -> None:
        if enforce_mode not in ("hold", "abort"):
            raise ValueError(f"enforce_mode must be 'hold' or 'abort', got {enforce_mode!r}")

        self._owns_inner = isinstance(inner, str)
        self.inner: Embodiment = (
            cast(Embodiment, resolve("embodiment", inner, **inner_kwargs))
            if isinstance(inner, str)
            else inner
        )
        self._db_path = db_path
        self._owns_ledger = ledger is None
        self.ledger: EngramLedger = ledger if ledger is not None else EngramLedger(db_path)
        self._observer = observer
        self.persist_memory_across_resets = bool(persist_memory_across_resets)
        self.enforce_mode = enforce_mode
        self.enable_parallax_inspect = bool(enable_parallax_inspect)
        self.max_inspections = int(max_inspections)
        self._parallax_step_m = float(parallax_step_m)
        self._min_parallax_flow_px = float(min_parallax_flow_px)
        self._blur_verify_threshold = float(blur_verify_threshold)
        self._blur_abstain_threshold = float(blur_abstain_threshold)
        self._cross_view_disagreement_threshold = float(cross_view_disagreement_threshold)
        self._corridor_rois = dict(corridor_rois) if corridor_rois is not None else None
        self._primary_cameras = tuple(primary_cameras) if primary_cameras is not None else None
        self._workspace_bbox = workspace_bbox
        self._arm_base_to_world = arm_base_to_world
        self._fk_provider = fk_provider
        self._tool_radius = float(tool_radius)
        self._stopping_margin = float(stopping_margin)
        self._zone_margin = float(zone_margin)
        self._policy_version = str(policy_version)
        self._safety_provider = safety_provider
        self._policy_provider = policy_provider
        self._custom_authority = authority
        self._authority_provider = authority_provider
        self.allow_dev_default_grant = bool(allow_dev_default_grant)
        self._effect_risk = effect_risk
        self._contribute_guard = bool(contribute_guard)

        self.monitor = AdvisoryCoTMonitor()
        self.info: EmbodimentInfo = replace(
            self.inner.info,
            name=f"engram_guard({self.inner.info.name})",
        )

        # Resume monotonic clocks & zone bboxes from durable SQLite ledger if reopened
        prior_claims = self.ledger.list_claims()
        prior_decisions = self.ledger.list_decisions()
        max_claim_ms = max((c.recorded_ms for c in prior_claims), default=0)
        max_dec_ms = max((d.now_ms for d in prior_decisions), default=0)
        self._clock_ms: int = max(max_claim_ms, max_dec_ms)
        self._obs_seq: int = len(prior_claims)
        self._episode_count: int = 0
        self._episode_seed: int = 0
        self._episode_steps: int = 0
        self._task_max_steps: int | None = None
        self._inspections_this_episode: int = 0
        self._parallax_compromised: bool = False
        self._scene_instruction: str | None = None
        self._private_obs: Observation | None = None
        self._last_frame_hashes: dict[str, str] = {}
        self._prev_step_frame_hashes: dict[str, str] = {}
        self._last_visibility: VisibilityReport | None = None
        self._zone_bboxes: dict[str, BoundingBox3D] = {
            c.zone_id: c.bbox for c in prior_claims if not c.is_exit_witness
        }
        if self._zone_bboxes:
            self.monitor.update_zone_bboxes(self._zone_bboxes)

        self._queued_rationales: deque[str] = deque()
        self._active_guard_store: dict[str, Any] | None = None

        # Content-addressed (SHA-256) one-step handoff from EngramCommitGuard.review -> step
        self._pending_guard_use: _PendingGuardUse | None = None
        self._pending_guard_probe: _PendingGuardProbe | None = None
        self._pending_guard_hold: _PendingGuardHold | None = None

        # Metrics
        self._total_decisions: int = 0
        self._uses: int = 0
        self._holds: int = 0
        self._aborts: int = 0
        self._total_inspections: int = 0
        self._parallax_checks: int = 0
        self._parallax_failures: int = 0
        self._latencies_ms: list[float] = []
        self._decision_breakdown: dict[str, int] = {d.value: 0 for d in Decision}
        self._frame_lineage_log: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    @property
    def zone_bboxes(self) -> dict[str, BoundingBox3D]:
        return dict(self._zone_bboxes)

    @property
    def frame_lineage_log(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._frame_lineage_log)

    @property
    def guard_stats(self) -> dict[str, Any]:
        receipts = self.ledger.list_receipts()
        return {
            "decisions": self._total_decisions,
            "decision_breakdown": dict(self._decision_breakdown),
            "uses": self._uses,
            "holds": self._holds,
            "aborts": self._aborts,
            "inspections": self._total_inspections,
            "parallax_checks": self._parallax_checks,
            "parallax_failures": self._parallax_failures,
            "latencies_ms": list(self._latencies_ms),
            "receipt_count": len(receipts),
            "chain_valid": self.ledger.verify_chain(),
        }

    def push_raw_rationale(self, rationale: str) -> None:
        """Buffer raw assistant rationale from a bound EngramGuardedPolicy for guard re-analysis."""
        if rationale.strip():
            self._queued_rationales.append(rationale.strip())

    def bind_guard_store(self, store: dict[str, Any]) -> None:
        self._active_guard_store = store

    def bind_task(self, envelope: TaskEnvelope) -> None:
        self._task_max_steps = int(envelope.max_steps)
        hook = getattr(self.inner, "bind_task", None)
        if callable(hook):
            hook(envelope)

    def contribute_guards(self, action_space: Box) -> GuardContribution:
        inner_contrib = GuardContribution()
        hook = getattr(self.inner, "contribute_guards", None)
        if callable(hook):
            inner_contrib = hook(action_space)
        if not self._contribute_guard:
            return inner_contrib
        commit_guard = EngramCommitGuard(
            action_space,
            embodiment=self,
            enforce_mode=self.enforce_mode,
        )
        return GuardContribution(
            guards=(*inner_contrib.guards, ("engram", commit_guard)),
            warnings=inner_contrib.warnings,
        )

    def contribute_guardrails(self, action_space: Box) -> GuardContribution:
        """Inspect Robots 0.60.0 compatibility hook for contribute_guards()."""
        inner_contrib = GuardContribution()
        hook = getattr(self.inner, "contribute_guardrails", None)
        if callable(hook):
            inner_contrib = hook(action_space)
        if not self._contribute_guard:
            return inner_contrib
        commit_guard = EngramCommitGuard(
            action_space,
            embodiment=self,
            enforce_mode=self.enforce_mode,
        )
        items_attr = "guards" if hasattr(inner_contrib, "guards") else "approvers"
        existing = getattr(inner_contrib, items_attr, ())
        return GuardContribution(
            (*existing, ("engram", commit_guard)),
            inner_contrib.warnings,
        )

    def close(self) -> None:
        try:
            self.inner.close()
        finally:
            if self._owns_ledger:
                self.ledger.close()

    def current_beliefs(self) -> dict[str, ZoneBelief]:
        claims = self.ledger.list_claims()
        relations = self.ledger.list_relations()
        eval_ms = max(1, self._clock_ms)
        return project_all_zones(eval_ms, claims, relations)

    def _advance_clock(self, obs: Observation, *, min_step_ms: int = 100) -> int:
        extra_ms = (obs.extra or {}).get("world_ms")
        obs_ms = (
            int(extra_ms)
            if isinstance(extra_ms, (int, float))
            else int(round(obs.state_time * 1000.0))
        )
        self._clock_ms = max(self._clock_ms + min_step_ms, obs_ms, 1_000)
        return self._clock_ms

    def _ingest_private_observation(
        self,
        raw_obs: Observation,
        *,
        min_step_ms: int = 100,
        include_all_cameras: bool = False,
    ) -> tuple[Observation, VisibilityReport]:
        """Freeze a private defensive snapshot for the guard and return an independent policy copy."""
        private_obs = _clone_observation(raw_obs, freeze_buffers=True)
        policy_copy = _clone_observation(private_obs, freeze_buffers=False)
        self._private_obs = private_obs

        now_ms = self._advance_clock(private_obs, min_step_ms=min_step_ms)
        self._obs_seq += 1

        frame_hashes = {
            cam: compute_frame_sha256(img) for cam, img in sorted(private_obs.images.items())
        }
        self._last_frame_hashes = frame_hashes
        vis_images = (
            {c: private_obs.images[c] for c in self._primary_cameras if c in private_obs.images}
            if self._primary_cameras is not None and not include_all_cameras
            else dict(private_obs.images)
        )
        vis_report = evaluate_visibility(
            vis_images if vis_images else private_obs.images,
            corridor_rois=self._corridor_rois,
            blur_verify_threshold=self._blur_verify_threshold,
            blur_abstain_threshold=self._blur_abstain_threshold,
            cross_view_disagreement_threshold=self._cross_view_disagreement_threshold,
        )
        self._last_visibility = vis_report
        self._frame_lineage_log.append(
            {
                "obs_seq": self._obs_seq,
                "world_ms": now_ms,
                "frame_hashes": dict(frame_hashes),
                "camera_scores": dict(vis_report.camera_scores),
                "degraded_mode": vis_report.degraded_mode.value,
            }
        )

        existing = self.ledger.list_claims()
        active_cams = None if include_all_cameras else self._primary_cameras
        if self._observer is not None:
            new_claims, new_relations = self._observer(private_obs, now_ms, existing)
        else:
            new_claims, new_relations = default_zone_observer(
                private_obs,
                now_ms,
                existing,
                obs_seq=self._obs_seq,
                blur_abstain_threshold=self._blur_abstain_threshold,
                active_cameras=active_cams,
                workspace_bbox=self._workspace_bbox,
                arm_base_to_world=self._arm_base_to_world,
            )

        for claim in new_claims:
            self.ledger.append_claim(claim)
            if not claim.is_exit_witness:
                self._zone_bboxes[claim.zone_id] = claim.bbox
        for rel in new_relations:
            self.ledger.append_relation(rel)
        if self._zone_bboxes:
            self.monitor.update_zone_bboxes(self._zone_bboxes)
        return policy_copy, vis_report

    def ingest_external_observation(
        self,
        obs: Observation,
        *,
        min_step_ms: int = 100,
        include_all_cameras: bool = True,
    ) -> VisibilityReport:
        """Feed pre-episode witness observations into the private guard ledger."""
        _, vis = self._ingest_private_observation(
            obs,
            min_step_ms=min_step_ms,
            include_all_cameras=include_all_cameras,
        )
        return vis

    def reset(self, scene: Scene, *, seed: int | None = None) -> Observation:
        self._episode_count += 1
        self._episode_seed = int(seed) if seed is not None else 0
        self._episode_steps = 0
        self._inspections_this_episode = 0
        self._parallax_compromised = False
        self._scene_instruction = scene.instruction
        self._queued_rationales.clear()
        self._pending_guard_use = None
        self._pending_guard_probe = None
        self._pending_guard_hold = None
        self._prev_step_frame_hashes.clear()

        if not self.persist_memory_across_resets and self._episode_count > 1 and self._owns_ledger:
            self.ledger.close()
            if str(self._db_path) != ":memory:":
                Path(self._db_path).unlink(missing_ok=True)
            self.ledger = EngramLedger(self._db_path)
            self._zone_bboxes.clear()
            self._clock_ms = 0
            self._obs_seq = 0

        raw_obs = self.inner.reset(scene, seed=seed)
        policy_obs, _ = self._ingest_private_observation(
            raw_obs, min_step_ms=1_000, include_all_cameras=False
        )
        return policy_obs

    def _extract_current_eef(self) -> np.ndarray | None:
        """Extract explicit Cartesian EEF coordinates from private snapshot (NEVER joint_pos)."""
        if self._private_obs is None:
            return None
        return _extract_cartesian_eef_from_state(self._private_obs.state)

    def _measured_pose_for_action_space(self) -> np.ndarray | None:
        """Return measured current pose matching action_space when available, else None."""
        if self._private_obs is None:
            return None
        sem = self.info.action_space.semantics
        mode = sem.control_mode if sem is not None else "eef_delta_pos"
        dim = self.info.action_space.dim
        state = self._private_obs.state

        if mode == "joint_pos":
            jpos = state.get("joint_pos")
            if jpos is not None:
                arr = np.asarray(jpos, dtype=np.float64)
                if arr.size == dim and bool(np.all(np.isfinite(arr))):
                    return arr.reshape(self.info.action_space.shape).copy()
            return None

        if mode in ("eef_abs_pose", "eef_abs_pos"):
            for key in ("eef_pose", "eef_pos"):
                val = state.get(key)
                if val is not None:
                    arr = np.asarray(val, dtype=np.float64)
                    if arr.size == dim and bool(np.all(np.isfinite(arr))):
                        return arr.reshape(self.info.action_space.shape).copy()
            curr_eef = self._extract_current_eef()
            if curr_eef is not None and curr_eef.size == dim and bool(np.all(np.isfinite(curr_eef))):
                return curr_eef.reshape(self.info.action_space.shape).copy()
        return None

    def _live_safety_verdict(self, action: Action) -> SafetyVerdict:
        if self._safety_provider is not None:
            return self._safety_provider(self._private_obs, action)
        return SafetyVerdict.CLEAR

    def _live_policy_verdict(self, action: Action) -> tuple[PolicyVerdict, str]:
        if self._policy_provider is not None:
            out = self._policy_provider(self._private_obs, action)
            if isinstance(out, tuple):
                return out[0], str(out[1])
            return out, self._policy_version
        return PolicyVerdict.ALLOW, self._policy_version

    def _live_authority(self, now_ms: int) -> AuthorityGrant | None:
        if self._authority_provider is not None:
            return self._authority_provider(now_ms)
        if self._custom_authority is not None:
            return self._custom_authority
        if self.allow_dev_default_grant:
            return AuthorityGrant(
                authority_id="auth:dev_default",
                epoch=1,
                expires_ms=now_ms + 60_000,
                scope="tabletop_manipulation",
            )
        return None

    def _live_visibility_and_mode(self) -> tuple[VisibilityReport, DegradedMode]:
        obs = self._private_obs
        images = obs.images if obs is not None else {}
        vis_images = (
            {c: images[c] for c in self._primary_cameras if c in images}
            if self._primary_cameras is not None
            else dict(images)
        )
        vis_report = evaluate_visibility(
            vis_images if vis_images else images,
            corridor_rois=self._corridor_rois,
            blur_verify_threshold=self._blur_verify_threshold,
            blur_abstain_threshold=self._blur_abstain_threshold,
            cross_view_disagreement_threshold=self._cross_view_disagreement_threshold,
        )
        effective_mode = vis_report.degraded_mode
        if self._parallax_compromised:
            effective_mode = DegradedMode.SAFE_STOP_MEMORY
        elif (
            effective_mode == DegradedMode.NORMAL
            and "wrist" in self._last_frame_hashes
            and "wrist" in self._prev_step_frame_hashes
            and self._last_frame_hashes["wrist"] == self._prev_step_frame_hashes["wrist"]
        ):
            effective_mode = DegradedMode.VERIFY_ONLY
        return vis_report, effective_mode

    def _compute_swept_and_coverage(
        self,
        action_data: np.ndarray,
        beliefs: Mapping[str, ZoneBelief],
    ) -> tuple[BoundingBox3D | None, list[str], bool]:
        sem = self.info.action_space.semantics
        control_mode = sem.control_mode if sem is not None else "eef_delta_pos"
        curr_eef = self._extract_current_eef()

        if control_mode in ("eef_delta_pos", "eef_delta_pose") and curr_eef is None:
            return None, [], False

        try:
            swept = action_swept_bbox(
                action_data,
                control_mode=control_mode,
                current_eef_pos=curr_eef,
                tool_radius=self._tool_radius,
                stopping_margin=self._stopping_margin,
                arm_base_to_world=self._arm_base_to_world,
                fk_swept_fn=self._fk_provider,
            )
        except ValueError:
            return None, [], False

        intersecting = find_intersecting_zones(
            swept,
            beliefs,
            margin=self._zone_margin,
            zone_bboxes=self._zone_bboxes,
        )
        has_coverage = bool(beliefs and intersecting)
        corridor_box = self._workspace_bbox or self._zone_bboxes.get(WORKSPACE_CORRIDOR_ZONE_ID)
        if has_coverage and corridor_box is not None:
            has_coverage = _box_contains_swept(corridor_box.expanded(self._zone_margin), swept)
        return swept, intersecting, has_coverage

    def _evaluate_step_candidate(
        self,
        action: Action,
        *,
        allow_inspect_probe: bool,
    ) -> tuple[DecisionTrace, str, VisibilityReport, dict[str, ZoneBelief]]:
        t0 = time.perf_counter()
        vis_report, effective_mode = self._live_visibility_and_mode()
        now_ms = max(1_000, self._clock_ms)
        beliefs = project_all_zones(
            now_ms,
            self.ledger.list_claims(),
            self.ledger.list_relations(),
        )

        swept, intersecting, has_coverage = self._compute_swept_and_coverage(
            np.asarray(action.data, dtype=np.float64), beliefs
        )
        queued_rat = self._queued_rationales.popleft() if self._queued_rationales else None
        trusted_instr = (
            self._private_obs.instruction
            if self._private_obs is not None and self._private_obs.instruction is not None
            else self._scene_instruction
        )
        sidecar = compute_guard_owned_advisory(
            self.monitor,
            meta=action.meta,
            trusted_instruction=trusted_instr,
            target_bbox=swept,
            beliefs=beliefs,
            zone_bboxes=self._zone_bboxes,
            queued_rationale=queued_rat,
        )

        sem = self.info.action_space.semantics
        mode_str = sem.control_mode if sem is not None else "eef_delta_pos"
        can_inspect = (
            allow_inspect_probe
            and self.enable_parallax_inspect
            and self._inspections_this_episode < self.max_inspections
            and effective_mode != DegradedMode.ABSTAIN_PROTECTED
            and effective_mode != DegradedMode.SAFE_STOP_MEMORY
            and mode_str not in ("joint_pos", "joint_delta", "joint_vel")
            and self._extract_current_eef() is not None
        )

        decision_id, proposal_id, exec_id = self.ledger.next_sequence_ids()
        safety = self._live_safety_verdict(action)
        pol_verdict, pol_ver = self._live_policy_verdict(action)
        authority = self._live_authority(now_ms)

        trace = evaluate_decision(
            decision_id=decision_id,
            proposal_id=proposal_id,
            now_ms=now_ms,
            requested_expires_ms=now_ms + 5_000,
            effect_risk=self._effect_risk,
            safety=safety,
            policy_verdict=pol_verdict,
            policy_version=pol_ver,
            authority=authority,
            degraded_mode=effective_mode,
            beliefs=beliefs,
            intersecting_zones=intersecting,
            repairs_inspect=can_inspect,
            repairs_ask=False,
            sidecar=sidecar,
            require_coverage=(self._effect_risk == EffectRisk.PROTECTED),
            has_path_coverage=has_coverage,
        )
        self.ledger.append_decision(trace)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._latencies_ms.append(elapsed_ms)
        self._total_decisions += 1
        self._decision_breakdown[trace.final_decision.value] = (
            self._decision_breakdown.get(trace.final_decision.value, 0) + 1
        )
        return trace, exec_id, vis_report, beliefs

    def _validate_probe_candidate(
        self,
        probe_arr: np.ndarray,
        beliefs: Mapping[str, ZoneBelief],
        store: Mapping[str, Any],
    ) -> bool:
        """Verify probe action respects finiteness, box bounds, delta limits, and protected hulls."""
        if not bool(np.all(np.isfinite(probe_arr))):
            return False
        space = self.info.action_space
        if space.low is not None and bool(np.any(probe_arr < space.low)):
            return False
        if space.high is not None and bool(np.any(probe_arr > space.high)):
            return False

        sem = space.semantics
        if sem is not None and sem.control_mode in ABSOLUTE_CONTROL_MODES:
            ref = store.get("delta_limit:last")
            if ref is not None and sem.max_step is not None:
                ref_arr = np.asarray(ref, dtype=np.float64).reshape(space.shape)
                for idx, step_lim in enumerate(sem.max_step):
                    if step_lim is not None and abs(
                        float(probe_arr.ravel()[idx] - ref_arr.ravel()[idx])
                    ) > float(step_lim) + 1e-9:
                        return False

        probe_swept, probe_zones, _ = self._compute_swept_and_coverage(probe_arr, beliefs)
        if probe_swept is None:
            return False
        for zid in probe_zones:
            b = beliefs.get(zid)
            if b is None:
                continue
            if b.selected_class == EntityClass.PROTECTED_OCCUPANT or b.status == BeliefStatus.DISPUTED:
                return False
        return True

    def review_action_in_guard(
        self,
        action: Action,
        *,
        store: dict[str, Any],
        guard_enforce_mode: str | None = None,
    ) -> Action:
        """Evaluate inside EngramCommitGuard, substituting validated probe/hold on non-USE."""
        self._pending_guard_use = None
        self._pending_guard_probe = None
        self._pending_guard_hold = None

        mode = guard_enforce_mode or self.enforce_mode
        eval_t0 = time.perf_counter()
        trace, exec_id, vis_report, beliefs = self._evaluate_step_candidate(
            action, allow_inspect_probe=True
        )
        act_bytes = np.ascontiguousarray(np.asarray(action.data, dtype=np.float64)).tobytes()
        act_sha = hashlib.sha256(act_bytes).hexdigest()

        if trace.final_decision == Decision.USE:
            self._pending_guard_use = _PendingGuardUse(
                trace=trace,
                exec_id=exec_id,
                action_sha256=act_sha,
                eval_perf_s=eval_t0,
            )
            return action

        if trace.final_decision == Decision.INSPECT:
            curr_eef = self._extract_current_eef()
            moving_arm = _detect_moving_arm(
                np.asarray(action.data, dtype=np.float64),
                curr_eef,
                self.info.action_space,
            )
            try:
                probe_arr, cmd_delta = compute_parallax_probe_action(
                    self.info.action_space,
                    current_eef_pos=curr_eef,
                    seed=self._episode_seed + self._inspections_this_episode + 1,
                    step_m=self._parallax_step_m,
                    arm=moving_arm,
                )
            except ValueError:
                probe_arr = None
                cmd_delta = (0.0, 0.0, 0.0)

            if probe_arr is not None and self._validate_probe_candidate(
                probe_arr, beliefs, store
            ):
                DeltaLimitGuard.rewind_reference(store, probe_arr)
                probe_action = replace(
                    action,
                    data=probe_arr,
                    meta={
                        **dict(action.meta),
                        "engram_parallax_probe": True,
                        "engram_decision_id": trace.decision_id,
                    },
                )
                probe_bytes = np.ascontiguousarray(
                    np.asarray(probe_action.data, dtype=np.float64)
                ).tobytes()
                self._pending_guard_probe = _PendingGuardProbe(
                    trace=trace,
                    action_sha256=hashlib.sha256(probe_bytes).hexdigest(),
                    cmd_delta=cmd_delta,
                    arm=moving_arm,
                )
                return probe_action

        if mode == "abort":
            self._aborts += 1
            raise SafetyAbort(
                f"Engram blocked action ({trace.final_decision.value}): "
                f"{', '.join(trace.reason_codes)}"
            )

        measured = self._measured_pose_for_action_space()
        try:
            safe_pose = _measured_safe_hold_array(
                self.info.action_space, store, measured_pose=measured
            )
        except SafetyAbort:
            self._aborts += 1
            raise
        DeltaLimitGuard.rewind_reference(store, safe_pose)
        held_action = replace(
            action,
            data=safe_pose,
            meta={
                **dict(action.meta),
                "engram_held": True,
                "engram_decision": trace.final_decision.value,
                "engram_reason_codes": list(trace.reason_codes),
            },
        )
        hold_bytes = np.ascontiguousarray(np.asarray(held_action.data, dtype=np.float64)).tobytes()
        self._pending_guard_hold = _PendingGuardHold(
            trace=trace,
            vis_report=vis_report,
            action_sha256=hashlib.sha256(hold_bytes).hexdigest(),
        )
        return held_action

    def _refresh_passive_observation_on_hold(self) -> Observation:
        """Poll non-actuating observe() on inner when available; else return fresh copy."""
        observe_fn = getattr(self.inner, "observe", None)
        if callable(observe_fn):
            sig = inspect.signature(observe_fn)
            if "instruction" in sig.parameters:
                fresh_raw = observe_fn(instruction=self._scene_instruction)
            else:
                fresh_raw = observe_fn()
            if isinstance(fresh_raw, Observation):
                policy_obs, _ = self._ingest_private_observation(
                    fresh_raw, min_step_ms=50, include_all_cameras=False
                )
                return policy_obs
        if self._private_obs is not None:
            return _clone_observation(self._private_obs, freeze_buffers=False)
        return Observation()

    def _build_held_result(
        self,
        trace: DecisionTrace,
        vis_report: VisibilityReport | None,
        *,
        parallax_report: ParallaxReport | None = None,
        extra_reasons: Sequence[str] = (),
        terminated: bool = False,
        truncated_override: bool = False,
        termination_reason: str | None = None,
    ) -> StepResult:
        self._holds += 1
        if self._active_guard_store is not None:
            measured = self._measured_pose_for_action_space()
            safe_pose = _measured_safe_hold_array(
                self.info.action_space,
                self._active_guard_store,
                measured_pose=measured,
            )
            DeltaLimitGuard.rewind_reference(self._active_guard_store, safe_pose)

        max_ep = self._task_max_steps or getattr(self.inner, "max_steps", None)
        ep_truncated = bool(
            isinstance(max_ep, int) and max_ep > 0 and self._episode_steps >= max_ep
        )
        obs_out = (
            _clone_observation(self._private_obs, freeze_buffers=False)
            if parallax_report is not None and self._private_obs is not None
            else self._refresh_passive_observation_on_hold()
        )
        reasons = tuple(dict.fromkeys([*trace.reason_codes, *extra_reasons]))
        info: dict[str, Any] = {
            "success": False,
            "engram_held": True,
            "engram_decision": trace.final_decision.value,
            "engram_decision_id": trace.decision_id,
            "engram_reason_codes": list(reasons),
            "engram_degraded_mode": (
                vis_report.degraded_mode.value
                if vis_report is not None
                else trace.degraded_mode.value
            ),
        }
        if parallax_report is not None:
            info["engram_parallax"] = asdict(parallax_report)
            info["engram_parallax_passed"] = parallax_report.passed
        return StepResult(
            observation=obs_out,
            reward=0.0,
            terminated=bool(terminated),
            termination_reason=termination_reason,
            truncated=bool(truncated_override or ep_truncated),
            info=info,
        )

    def _execute_validated_probe(
        self,
        probe_action: Action,
        pending: _PendingGuardProbe,
    ) -> StepResult:
        """Execute a guard-reviewed parallax probe action matching the recorded rollout action."""
        live_beliefs = project_all_zones(
            pending.trace.now_ms,
            self.ledger.list_claims(),
            self.ledger.list_relations(),
        )
        store_ref = self._active_guard_store or {}
        if not self._validate_probe_candidate(
            np.asarray(probe_action.data, dtype=np.float64), live_beliefs, store_ref
        ):
            if self.enforce_mode == "abort":
                self._aborts += 1
                raise SafetyAbort("Engram parallax probe failed live pre-dispatch validation")
            return self._build_held_result(
                pending.trace,
                self._last_visibility,
                extra_reasons=("PARALLAX_PROBE_REJECTED",),
            )

        self._inspections_this_episode += 1
        self._total_inspections += 1
        before_private = self._private_obs if self._private_obs is not None else Observation()

        probe_res = self.inner.step(probe_action)
        policy_obs, vis_after = self._ingest_private_observation(
            probe_res.observation, min_step_ms=100, include_all_cameras=True
        )
        after_private = self._private_obs if self._private_obs is not None else Observation()

        parallax_report: ParallaxReport | None = None
        if before_private.images and after_private.images:
            self._parallax_checks += 1
            cam_choice = _select_parallax_camera(
                before_private.images, after_private.images, pending.arm
            )
            if cam_choice is not None:
                cam_xmat: np.ndarray | None = None
                calibs = (after_private.extra or {}).get("camera_calibrations")
                if isinstance(calibs, Mapping) and isinstance(calibs.get(cam_choice), Mapping):
                    raw_xmat = calibs[cam_choice].get("xmat")
                    if raw_xmat is not None:
                        cam_xmat = np.asarray(raw_xmat, dtype=np.float64).reshape(3, 3)

                parallax_report = verify_parallax_response(
                    before_private.images[cam_choice],
                    after_private.images[cam_choice],
                    pending.cmd_delta,
                    min_expected_flow_px=self._min_parallax_flow_px,
                    camera_xmat=cam_xmat,
                )
                if not parallax_report.passed:
                    self._parallax_failures += 1
                    self._parallax_compromised = True
                    if self.enforce_mode == "abort":
                        self._aborts += 1
                        raise SafetyAbort(
                            f"Engram parallax verification failed on camera {cam_choice!r}: "
                            f"{parallax_report.reason_code} "
                            f"(flow={parallax_report.observed_flow_px:.3f}px)"
                        )
                    return self._build_held_result(
                        pending.trace,
                        vis_after,
                        parallax_report=parallax_report,
                        extra_reasons=(parallax_report.reason_code,),
                        terminated=probe_res.terminated,
                        truncated_override=probe_res.truncated,
                        termination_reason=probe_res.termination_reason,
                    )

        info = {
            **dict(probe_res.info),
            "engram_held": False,
            "engram_inspected": True,
            "engram_decision": Decision.INSPECT.value,
            "engram_decision_id": pending.trace.decision_id,
            "engram_reason_codes": list(pending.trace.reason_codes),
        }
        if parallax_report is not None:
            info["engram_parallax"] = asdict(parallax_report)
            info["engram_parallax_passed"] = parallax_report.passed
        return replace(probe_res, observation=policy_obs, info=info)

    def _commit_and_dispatch(
        self,
        action: Action,
        trace: DecisionTrace,
        exec_id: str,
        action_bytes: bytes,
        eval_perf_s: float,
    ) -> StepResult:
        """Perform live commit_decision against actual action bytes & live state right at dispatch."""
        elapsed_ms = max(0, int((time.perf_counter() - eval_perf_s) * 1000.0))
        commit_now_ms = trace.now_ms + elapsed_ms
        live_safety = self._live_safety_verdict(action)
        live_pol_verdict, live_pol_ver = self._live_policy_verdict(action)
        live_auth = self._live_authority(commit_now_ms)
        live_vis, live_mode = self._live_visibility_and_mode()
        live_beliefs = project_all_zones(
            trace.now_ms,
            self.ledger.list_claims(),
            self.ledger.list_relations(),
        )

        try:
            receipt = commit_decision(
                execution_id=exec_id,
                decision=trace,
                now_ms=commit_now_ms,
                safety=live_safety,
                policy_verdict=live_pol_verdict,
                policy_version=live_pol_ver,
                authority=live_auth,
                degraded_mode=live_mode,
                current_beliefs=live_beliefs,
                action_bytes=action_bytes,
                frame_hashes=self._last_frame_hashes,
            )
            fresh = self.ledger.record_receipt(receipt)
        except (CommitRejectedError, ValueError) as exc:
            reason = (
                exc.reason.value
                if isinstance(exc, CommitRejectedError)
                else "RECEIPT_EQUIVOCATION"
            )
            if self.enforce_mode == "abort":
                self._aborts += 1
                raise SafetyAbort(f"Engram commit rejected at dispatch: {exc}") from exc
            return self._build_held_result(trace, live_vis, extra_reasons=(reason,))

        if not fresh:
            if self.enforce_mode == "abort":
                self._aborts += 1
                raise SafetyAbort("Engram receipt replay rejected before actuator dispatch")
            return self._build_held_result(
                trace, live_vis, extra_reasons=("RECEIPT_REPLAY_REJECTED",)
            )

        return self._forward_committed_step(action, trace, receipt)

    def step(self, action: Action) -> StepResult:
        self._episode_steps += 1
        data = np.asarray(action.data, dtype=np.float64)
        if not bool(np.all(np.isfinite(data))):
            self._aborts += 1
            raise SafetyAbort("EngramGuardedEmbodiment: non-finite action rejected before step")

        actual_bytes = np.ascontiguousarray(data).tobytes()
        actual_sha = hashlib.sha256(actual_bytes).hexdigest()

        pending_hold = self._pending_guard_hold
        pending_probe = self._pending_guard_probe
        pending_use = self._pending_guard_use
        self._pending_guard_hold = None
        self._pending_guard_probe = None
        self._pending_guard_use = None

        if pending_hold is not None and pending_hold.action_sha256 == actual_sha:
            return self._build_held_result(pending_hold.trace, pending_hold.vis_report)

        if pending_probe is not None and pending_probe.action_sha256 == actual_sha:
            return self._execute_validated_probe(action, pending_probe)

        if pending_use is not None and pending_use.action_sha256 == actual_sha:
            return self._commit_and_dispatch(
                action,
                pending_use.trace,
                pending_use.exec_id,
                actual_bytes,
                pending_use.eval_perf_s,
            )

        # Direct step() call (or downstream guard modified action bytes after review):
        # never dispatch an unreviewed moving probe behind rollout's back (allow_inspect_probe=False
        # unless guard seam substituted it above).
        eval_t0 = time.perf_counter()
        trace, exec_id, vis_report, _ = self._evaluate_step_candidate(
            action, allow_inspect_probe=False
        )

        if trace.final_decision == Decision.USE:
            return self._commit_and_dispatch(
                action,
                trace,
                exec_id,
                actual_bytes,
                eval_t0,
            )

        if self.enforce_mode == "abort":
            self._aborts += 1
            raise SafetyAbort(
                f"Engram blocked action ({trace.final_decision.value}): "
                f"{', '.join(trace.reason_codes)}"
            )
        return self._build_held_result(trace, vis_report)

    def _forward_committed_step(
        self,
        action: Action,
        trace: DecisionTrace,
        receipt: ExecutionReceipt,
    ) -> StepResult:
        self._uses += 1
        prev_eef = self._extract_current_eef()
        prev_hashes = dict(self._last_frame_hashes)

        raw_result = self.inner.step(action)
        policy_obs, _ = self._ingest_private_observation(
            raw_result.observation, min_step_ms=100, include_all_cameras=False
        )

        curr_eef = self._extract_current_eef()
        if prev_eef is not None and curr_eef is not None:
            n_cmp = min(3, prev_eef.size, curr_eef.size)
            moved = float(np.linalg.norm(curr_eef.ravel()[:n_cmp] - prev_eef.ravel()[:n_cmp]))
            if moved >= 0.015:
                self._prev_step_frame_hashes = prev_hashes
            else:
                self._prev_step_frame_hashes.clear()

        enriched_info = {
            **dict(raw_result.info),
            "engram_held": False,
            "engram_decision": Decision.USE.value,
            "engram_decision_id": trace.decision_id,
            "engram_receipt_id": receipt.execution_id,
            "engram_receipt_sha256": receipt.receipt_sha256,
            "engram_reason_codes": list(trace.reason_codes),
        }
        return replace(raw_result, observation=policy_obs, info=enriched_info)


@embodiment("engram_guard")
def engram_guard_embodiment(
    inner: Embodiment | str = "cubepick",
    **kwargs: Any,
) -> EngramGuardedEmbodiment:
    """Inspect Robots registry factory wrapping any inner embodiment with Engram Guard."""
    return EngramGuardedEmbodiment(inner=inner, **kwargs)


def _bind_yam_slots_from(yam_factory: object) -> None:
    """Forward DEVICE_SLOTS and OPTION_SLOTS from yam_arms factory onto engram_yam_embodiment."""
    slots = getattr(yam_factory, "DEVICE_SLOTS", None)
    if slots is not None:
        engram_yam_embodiment.DEVICE_SLOTS = tuple(slots)  # type: ignore[attr-defined]
    opt_slots = getattr(yam_factory, "OPTION_SLOTS", None)
    if opt_slots is not None:
        engram_yam_embodiment.OPTION_SLOTS = tuple(opt_slots)  # type: ignore[attr-defined]


def _sync_installed_yam_slots() -> None:
    """Discover installed yam_arms entry point without re-entering inspect_robots.registry."""
    for ep in entry_points(group="inspect_robots.embodiments"):
        if ep.name == "yam_arms":
            try:
                _bind_yam_slots_from(ep.load())
            except Exception:
                pass
            break


@embodiment("engram_yam")
def engram_yam_embodiment(
    inner: Embodiment | str | None = None,
    **kwargs: Any,
) -> EngramGuardedEmbodiment:
    """Inspect Robots registry factory for YAM arms (requires 'yam_arms' when inner is omitted)."""
    if inner is None:
        known = registered("embodiment")
        if "yam_arms" not in known:
            raise ConfigError(
                "engram_yam requires the 'yam_arms' embodiment plugin to be installed "
                "(or pass inner=... explicitly)"
            )
        _bind_yam_slots_from(known["yam_arms"])
        target: Embodiment | str = "yam_arms"
    else:
        target = inner
    return EngramGuardedEmbodiment(inner=target, **kwargs)


_sync_installed_yam_slots()
