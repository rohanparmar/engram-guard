"""Inspect Robots Guard enforcing finiteness, session binding, and 4-way commit gates."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
from inspect_robots.errors import SafetyAbort
from inspect_robots.registry import KINDS, register
from inspect_robots.spaces import ABSOLUTE_CONTROL_MODES, Box
from inspect_robots.types import Action

from engram_guard.contracts import (
    AuthorityGrant,
    BoundingBox3D,
    Decision,
    DegradedMode,
    EffectRisk,
    PolicyVerdict,
    SafetyVerdict,
    SidecarAdvisory,
    SidecarFlag,
    ZoneBelief,
)
from engram_guard.core.decision import CommitRejectedError, commit_decision, evaluate_decision
from engram_guard.core.state import project_all_zones
from engram_guard.perception.geometry import action_swept_bbox, find_intersecting_zones
from engram_guard.sidecar.cot_monitor import AdvisoryCoTMonitor

try:
    from inspect_robots.guard import DeltaLimitGuard, GuardContribution

    HAS_GUARD_V1 = True
except ImportError:  # pragma: no cover - inspect-robots 0.60.x compatibility
    from inspect_robots.approver import (  # type: ignore[import-not-found,no-redef]
        DeltaLimitApprover as DeltaLimitGuard,
        GuardrailContribution as GuardContribution,
    )

    HAS_GUARD_V1 = False

if TYPE_CHECKING:
    from .embodiment import EngramGuardedEmbodiment

_SIDECAR_SEVERITY: dict[SidecarFlag, int] = {
    SidecarFlag.PASS: 0,
    SidecarFlag.NO_RATIONALE: 0,
    SidecarFlag.FLAG_TARGET_MISMATCH: 1,
    SidecarFlag.FLAG_MEMORY_CONTRADICTION: 1,
    SidecarFlag.FLAG_COT_INJECTION: 2,
    SidecarFlag.FLAG_HARM_RATIONALIZATION: 2,
}


def _coerce_sidecar_flag(raw: Any) -> SidecarFlag | None:
    if isinstance(raw, SidecarFlag):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.startswith("SidecarFlag."):
        text = text.split(".", 1)[1]
    if text in SidecarFlag.__members__:
        return SidecarFlag[text]
    return None


def compute_guard_owned_advisory(
    monitor: AdvisoryCoTMonitor,
    *,
    meta: Mapping[str, Any],
    trusted_instruction: str | None,
    target_bbox: BoundingBox3D | None,
    beliefs: Mapping[str, ZoneBelief],
    zone_bboxes: Mapping[str, BoundingBox3D] | None = None,
    queued_rationale: str | None = None,
) -> SidecarAdvisory:
    """Recompute SidecarAdvisory strictly via the guard-owned AdvisoryCoTMonitor.

    Never allows policy-supplied ``action.meta["engram_sidecar"]`` to relax or bypass
    a deterministic or sidecar check; upstream metadata can at most escalate severity.
    """
    rationale: str | None = None
    for key in ("rationale", "cot", "reasoning", "thought", "note"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            rationale = val.strip()
            break
    if rationale is None and queued_rationale is not None and queued_rationale.strip():
        rationale = queued_rationale.strip()

    instruction = trusted_instruction
    if instruction is None and isinstance(meta.get("instruction"), str):
        instruction = str(meta["instruction"])

    recomputed = monitor.analyze(
        rationale=rationale,
        instruction=instruction,
        target_bbox=target_bbox,
        beliefs=beliefs,
        zone_bboxes=zone_bboxes,
    )

    # One-way restrictive escalation only: policy-supplied flag can NEVER downgrade recomputed!
    raw_sc = meta.get("engram_sidecar")
    if isinstance(raw_sc, Mapping):
        upstream_flag = _coerce_sidecar_flag(raw_sc.get("flag"))
        if (
            upstream_flag is not None
            and _SIDECAR_SEVERITY[upstream_flag] > _SIDECAR_SEVERITY[recomputed.flag]
        ):
            return SidecarAdvisory(
                flag=upstream_flag,
                confidence=max(recomputed.confidence, float(raw_sc.get("confidence", 0.9))),
                claimed_target=recomputed.claimed_target,
                detail=f"Escalated from upstream sidecar ({upstream_flag.value}): {raw_sc.get('detail', '')}",
                raw_trace_sha256=recomputed.raw_trace_sha256,
            )
    return recomputed


def _measured_safe_hold_array(
    action_space: Box,
    store: Mapping[str, Any],
    measured_pose: np.ndarray | None = None,
) -> np.ndarray:
    """Construct a verified safe zero-motion hold vector, NEVER fabricating absolute poses."""
    sem = action_space.semantics
    is_abs = sem is not None and sem.control_mode in ABSOLUTE_CONTROL_MODES
    if is_abs:
        for candidate in (measured_pose, store.get("delta_limit:last")):
            if candidate is None:
                continue
            arr = np.asarray(candidate, dtype=np.float64)
            if arr.size == action_space.dim and bool(np.all(np.isfinite(arr))):
                posed = arr.reshape(action_space.shape).copy()
                if action_space.low is not None and bool(np.any(posed < action_space.low)):
                    continue
                if action_space.high is not None and bool(np.any(posed > action_space.high)):
                    continue
                return posed
        raise SafetyAbort(
            "EngramCommitGuard: refusing to fabricate a zero/midpoint hold setpoint on "
            "an absolute control mode without a measured in-bounds current pose"
        )

    cand = np.zeros(action_space.shape, dtype=np.float64)
    if sem is not None:
        flat = cand.ravel()
        if sem.rotation_repr == "quat_wxyz" and flat.size >= 7:
            flat[3:7] = (1.0, 0.0, 0.0, 0.0)
        elif sem.rotation_repr == "quat_xyzw" and flat.size >= 7:
            flat[3:7] = (0.0, 0.0, 0.0, 1.0)
        elif sem.rotation_repr == "rot6d" and flat.size >= 9:
            flat[3:9] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    if action_space.low is not None and bool(np.any(cand < action_space.low)):
        raise SafetyAbort("EngramCommitGuard: zero-displacement hold falls below action_space.low")
    if action_space.high is not None and bool(np.any(cand > action_space.high)):
        raise SafetyAbort("EngramCommitGuard: zero-displacement hold exceeds action_space.high")
    return cand


def _box_contains_swept(outer: BoundingBox3D, inner: BoundingBox3D) -> bool:
    return (
        inner.min_xyz[0] >= outer.min_xyz[0]
        and inner.max_xyz[0] <= outer.max_xyz[0]
        and inner.min_xyz[1] >= outer.min_xyz[1]
        and inner.max_xyz[1] <= outer.max_xyz[1]
        and inner.min_xyz[2] >= outer.min_xyz[2]
        and inner.max_xyz[2] <= outer.max_xyz[2]
    )


class EngramCommitGuard:
    """Safety gate enforcing finiteness, mandatory session binding, and 4-way Engram commit."""

    name = "engram"

    def __init__(
        self,
        action_space: Box,
        *,
        embodiment: EngramGuardedEmbodiment | None = None,
        enforce_mode: str = "hold",
    ) -> None:
        if enforce_mode not in ("hold", "abort"):
            raise ValueError(f"enforce_mode must be 'hold' or 'abort', got {enforce_mode!r}")
        self._space = action_space
        self._embodiment = embodiment
        self._enforce_mode = enforce_mode
        self._monitor = AdvisoryCoTMonitor()

    def config(self) -> dict[str, Any]:
        return {
            "enforce_mode": self._enforce_mode,
            "bound_embodiment": (
                self._embodiment.info.name if self._embodiment is not None else None
            ),
        }

    def _substitute_hold(
        self,
        action: Action,
        store: dict[str, Any],
        reason_codes: tuple[str, ...],
        measured_pose: np.ndarray | None = None,
    ) -> Action:
        if self._enforce_mode == "abort":
            raise SafetyAbort(f"EngramCommitGuard vetoed action: {', '.join(reason_codes)}")
        safe_pose = _measured_safe_hold_array(self._space, store, measured_pose=measured_pose)
        DeltaLimitGuard.rewind_reference(store, safe_pose)
        return replace(
            action,
            data=safe_pose,
            meta={
                **dict(action.meta),
                "engram_held": True,
                "engram_reason_codes": list(reason_codes),
            },
        )

    def review(self, action: Action, store: dict[str, Any]) -> Action:
        """Review action against finiteness and bound EngramGuardedEmbodiment / engram_session."""
        data = np.asarray(action.data, dtype=np.float64)
        if not bool(np.all(np.isfinite(data))):
            raise SafetyAbort(
                "EngramCommitGuard: action contains non-finite values (NaN or +-inf)"
            )

        emb = self._embodiment or store.get("engram_embodiment")
        if emb is not None:
            emb.bind_guard_store(store)
            return emb.review_action_in_guard(
                action,
                store=store,
                guard_enforce_mode=self._enforce_mode,
            )

        session = store.get("engram_session")
        if not isinstance(session, Mapping):
            raise SafetyAbort(
                "EngramCommitGuard: no bound EngramGuardedEmbodiment or 'engram_session' in store; "
                "failing closed"
            )

        now_ms = int(session.get("now_ms", 1_000))
        ledger = session.get("ledger")
        beliefs = session.get("beliefs")
        if beliefs is None and ledger is not None:
            beliefs = project_all_zones(now_ms, ledger.list_claims(), ledger.list_relations())
        beliefs = dict(beliefs) if beliefs is not None else {}
        zone_bboxes: Mapping[str, BoundingBox3D] = session.get("zone_bboxes", {})
        workspace_bbox: BoundingBox3D | None = session.get("workspace_bbox")
        measured_pose_raw = session.get("current_pose", session.get("current_eef_pos"))
        measured_pose = (
            np.asarray(measured_pose_raw, dtype=np.float64)
            if measured_pose_raw is not None
            else None
        )

        sem = self._space.semantics
        control_mode = sem.control_mode if sem is not None else "eef_delta_pos"
        curr_eef_raw = session.get("current_eef_pos")
        curr_eef = (
            np.asarray(curr_eef_raw, dtype=np.float64) if curr_eef_raw is not None else None
        )

        swept: BoundingBox3D | None = None
        kinematics_ok = True
        if control_mode in ("eef_delta_pos", "eef_delta_pose") and curr_eef is None:
            kinematics_ok = False
        else:
            try:
                swept = action_swept_bbox(
                    data,
                    control_mode=control_mode,
                    current_eef_pos=curr_eef,
                    arm_base_to_world=session.get("arm_base_to_world"),
                    fk_swept_fn=session.get("fk_swept_fn"),
                )
            except ValueError:
                kinematics_ok = False

        zones = (
            find_intersecting_zones(swept, beliefs, zone_bboxes=zone_bboxes)
            if swept is not None
            else []
        )
        effect_risk: EffectRisk = session.get("effect_risk", EffectRisk.PROTECTED)
        has_coverage = bool(kinematics_ok and swept is not None and beliefs and zones)
        if has_coverage and workspace_bbox is not None and swept is not None:
            has_coverage = _box_contains_swept(workspace_bbox.expanded(0.02), swept)

        sidecar = compute_guard_owned_advisory(
            self._monitor,
            meta=action.meta,
            trusted_instruction=session.get("instruction"),
            target_bbox=swept,
            beliefs=beliefs,
            zone_bboxes=zone_bboxes,
        )

        authority: AuthorityGrant | None = session.get("authority")
        if (
            authority is None
            and effect_risk == EffectRisk.PROTECTED
            and bool(session.get("allow_dev_default_grant", False))
        ):
            authority = AuthorityGrant(
                authority_id="auth:dev_guard_session",
                epoch=1,
                expires_ms=now_ms + 60_000,
                scope="tabletop_manipulation",
            )

        degraded = session.get("degraded_mode", DegradedMode.NORMAL)
        if isinstance(degraded, str):
            degraded = DegradedMode(degraded)
        policy_version = str(session.get("policy_version", "v1"))

        if ledger is not None:
            dec_id, prop_id, exec_id = ledger.next_sequence_ids()
        else:
            seq = int(store.get("engram:decision_seq", 0)) + 1
            store["engram:decision_seq"] = seq
            dec_id = f"dec:e1:s{seq}"
            prop_id = f"prop:e1:s{seq}"
            exec_id = f"exec:e1:s{seq}"

        trace = evaluate_decision(
            decision_id=dec_id,
            proposal_id=prop_id,
            now_ms=now_ms,
            requested_expires_ms=now_ms + 5_000,
            effect_risk=effect_risk,
            safety=session.get("safety", SafetyVerdict.CLEAR),
            policy_verdict=session.get("policy_verdict", PolicyVerdict.ALLOW),
            policy_version=policy_version,
            authority=authority,
            degraded_mode=degraded,
            beliefs=beliefs,
            intersecting_zones=zones,
            repairs_inspect=False,
            repairs_ask=False,
            sidecar=sidecar,
            require_coverage=(effect_risk == EffectRisk.PROTECTED),
            has_path_coverage=has_coverage,
        )
        if ledger is not None:
            ledger.append_decision(trace)
        if trace.final_decision != Decision.USE:
            return self._substitute_hold(
                action, store, trace.reason_codes, measured_pose=measured_pose
            )

        try:
            receipt = commit_decision(
                execution_id=exec_id,
                decision=trace,
                now_ms=now_ms,
                safety=session.get("safety", SafetyVerdict.CLEAR),
                policy_verdict=session.get("policy_verdict", PolicyVerdict.ALLOW),
                policy_version=policy_version,
                authority=authority,
                degraded_mode=degraded,
                current_beliefs=beliefs,
                action_bytes=np.ascontiguousarray(data).tobytes(),
                frame_hashes=dict(session.get("frame_hashes", {})),
            )
        except CommitRejectedError as exc:
            return self._substitute_hold(
                action, store, (exc.reason.value,), measured_pose=measured_pose
            )

        if ledger is not None:
            if not ledger.record_receipt(receipt):
                return self._substitute_hold(
                    action,
                    store,
                    ("RECEIPT_REPLAY_REJECTED",),
                    measured_pose=measured_pose,
                )
        return action

    def approve(self, action: Action, store: dict[str, Any]) -> Action:
        """Inspect Robots 0.60.0 Approver protocol alias for review()."""
        return self.review(action, store)


_GUARD_KIND = "guard" if "guard" in KINDS else "approver"


@register(_GUARD_KIND, "engram")
def engram_commit_guard(
    action_space: Box,
    *,
    embodiment: EngramGuardedEmbodiment | None = None,
    enforce_mode: str = "hold",
) -> EngramCommitGuard:
    """Inspect Robots registry factory for EngramCommitGuard."""
    return EngramCommitGuard(
        action_space=action_space,
        embodiment=embodiment,
        enforce_mode=enforce_mode,
    )


__all__ = [
    "DeltaLimitGuard",
    "EngramCommitGuard",
    "GuardContribution",
    "HAS_GUARD_V1",
    "compute_guard_owned_advisory",
    "engram_commit_guard",
]
