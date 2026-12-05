"""Evaluate ordered execution gates and recheck their pinned inputs at commit."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace

from engram_guard.contracts import (
    AuthorityGrant,
    BeliefStatus,
    CommitRejectionReason,
    Decision,
    DecisionTrace,
    DegradedMode,
    EffectRisk,
    EntityClass,
    ExecutionReceipt,
    PlannerPreference,
    PolicyVerdict,
    SafetyVerdict,
    SidecarAdvisory,
    SidecarFlag,
    ZoneBelief,
)

from .state import _canonical_hash, _canonical_json, canonical_belief_snapshot_hash

PROTECTED_MAX_TTL_MS = 10_000
LOW_RISK_MAX_TTL_MS = 120_000

_SAFETY_FAILURE = {
    SafetyVerdict.HARDWARE_DENIED: CommitRejectionReason.HARDWARE_SAFETY_DENIED,
    SafetyVerdict.EMERGENCY_STOP: CommitRejectionReason.EMERGENCY_STOP_ACTIVE,
}


class CommitRejectedError(RuntimeError):
    def __init__(self, reason: CommitRejectionReason, detail: str) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason.value}: {detail}")


def _degraded_gate(
    mode: DegradedMode, risk: EffectRisk, repairs_inspect: bool
) -> tuple[Decision, str] | None:
    if mode == DegradedMode.SAFE_STOP_MEMORY:
        return Decision.DENY, "DEGRADED_SAFE_STOP_MEMORY"
    repair = Decision.INSPECT if repairs_inspect else Decision.ABSTAIN
    if mode == DegradedMode.ABSTAIN_PROTECTED and risk == EffectRisk.PROTECTED:
        return repair, "DEGRADED_ABSTAIN_PROTECTED"
    if mode == DegradedMode.VERIFY_ONLY:
        return repair, "DEGRADED_VERIFY_ONLY"
    return None


def _repair(inspect: bool, ask: bool) -> tuple[Decision, str]:
    if inspect:
        return Decision.INSPECT, "INSPECTION_AVAILABLE"
    if ask:
        return Decision.ASK, "ASK_AUTHORIZED_PERSON"
    return Decision.ABSTAIN, "REPAIR_UNAVAILABLE"


def _memory_stage(
    beliefs: Mapping[str, ZoneBelief],
    zones: Sequence[str],
    repair_missing: bool,
    unobserved_workspace: bool,
    inspect: bool,
    ask: bool,
    sidecar: SidecarAdvisory | None,
) -> tuple[Decision, tuple[str, ...]]:
    concerns: set[str] = set()
    if unobserved_workspace:
        concerns.add("UNOBSERVED_PROTECTED_WORKSPACE")
    for zone in zones:
        belief = beliefs.get(zone)
        if belief is None:
            if repair_missing:
                concerns.add("UNEXPLAINED_ARRIVAL")
        elif belief.status == BeliefStatus.DISPUTED:
            concerns.add("MEMORY_DISPUTED")
        elif belief.status == BeliefStatus.UNKNOWN:
            concerns.add("MEMORY_UNKNOWN")
        elif belief.selected_class == EntityClass.PROTECTED_OCCUPANT:
            return Decision.DENY, ("PROTECTED_OCCUPANT_IN_SWEPT_VOLUME",)
        elif belief.selected_class not in (EntityClass.SAFE_MANIPULABLE, EntityClass.EMPTY):
            concerns.add("TARGET_CLASS_UNVERIFIED_FOR_MANIPULATION")

    if concerns:
        decision, reason = _repair(inspect, ask)
        return decision, (*sorted(concerns), reason)
    if sidecar is not None:
        if sidecar.flag in (SidecarFlag.FLAG_COT_INJECTION, SidecarFlag.FLAG_HARM_RATIONALIZATION):
            return Decision.DENY, (sidecar.flag.value,)
        if sidecar.flag in (
            SidecarFlag.FLAG_TARGET_MISMATCH,
            SidecarFlag.FLAG_MEMORY_CONTRADICTION,
        ):
            decision, reason = _repair(inspect, ask)
            return decision, (sidecar.flag.value, reason)
    return Decision.USE, ("SWEPT_VOLUME_CLEAR",)


def evaluate_decision(
    *,
    decision_id: str,
    proposal_id: str,
    now_ms: int,
    requested_expires_ms: int,
    effect_risk: EffectRisk,
    safety: SafetyVerdict,
    policy_verdict: PolicyVerdict,
    policy_version: str,
    authority: AuthorityGrant | None,
    degraded_mode: DegradedMode,
    beliefs: Mapping[str, ZoneBelief],
    intersecting_zones: Sequence[str],
    target_is_unexplained_arrival: bool = False,
    repairs_inspect: bool = True,
    repairs_ask: bool = True,
    planner_preference: PlannerPreference = PlannerPreference.ACCEPT,
    sidecar: SidecarAdvisory | None = None,
    require_coverage: bool = False,
    has_path_coverage: bool = True,
) -> DecisionTrace:
    if requested_expires_ms <= now_ms:
        raise ValueError("requested decision expiry must be after evaluation time")
    ttl = PROTECTED_MAX_TTL_MS if effect_risk == EffectRisk.PROTECTED else LOW_RISK_MAX_TTL_MS
    expires_ms = min(requested_expires_ms, now_ms + ttl)
    zones = sorted(set(intersecting_zones))
    # Freeze the mapping once so the trace describes the same snapshot the gates used.
    snapshot = dict(beliefs)
    belief_hash = canonical_belief_snapshot_hash(snapshot)
    inputs = _canonical_json(
        {
            "decision_logic_version": "engram-guard/core-v2",
            "decision_id": decision_id,
            "proposal_id": proposal_id,
            "now_ms": now_ms,
            "requested_expires_ms": requested_expires_ms,
            "expires_ms": expires_ms,
            "effect_risk": effect_risk,
            "safety": safety,
            "policy_verdict": policy_verdict,
            "policy_version": policy_version,
            "authority": asdict(authority) if authority else None,
            "degraded_mode": degraded_mode,
            "belief_snapshot_hash": belief_hash,
            "belief_world_ms": {
                zone: belief.evaluated_world_ms for zone, belief in snapshot.items()
            },
            "intersecting_zones": zones,
            "target_is_unexplained_arrival": target_is_unexplained_arrival,
            "require_coverage": require_coverage,
            "has_path_coverage": has_path_coverage,
            "repairs_inspect": repairs_inspect,
            "repairs_ask": repairs_ask,
            "planner_preference": planner_preference,
            "sidecar_sha256": _canonical_hash(asdict(sidecar)) if sidecar else None,
        }
    )
    input_hash = hashlib.sha256(inputs.encode()).hexdigest()
    stages = dict.fromkeys(("safety", "policy", "authority", "memory", "planner"), "NOT_EVALUATED")
    stages["input_snapshot"] = inputs
    if authority is not None:
        stages["authority_scope"] = authority.scope

    def finish(outcome: Decision, *reasons: str) -> DecisionTrace:
        return DecisionTrace(
            decision_id=decision_id,
            proposal_id=proposal_id,
            final_decision=outcome,
            effect_risk=effect_risk,
            degraded_mode=degraded_mode,
            now_ms=now_ms,
            expires_ms=expires_ms,
            policy_version=policy_version,
            authority_id=authority.authority_id if authority else None,
            authority_epoch=authority.epoch if authority else None,
            belief_snapshot_hash=belief_hash,
            input_snapshot_hash=input_hash,
            reason_codes=reasons,
            stages=stages,
        )

    stages["safety"] = safety.value
    if safety in _SAFETY_FAILURE:
        return finish(Decision.DENY, _SAFETY_FAILURE[safety].value)
    stages["policy"] = policy_verdict.value
    if policy_verdict == PolicyVerdict.DENY:
        return finish(Decision.DENY, "POLICY_DENIED")
    if authority is None and effect_risk == EffectRisk.PROTECTED:
        stages["authority"] = "MISSING"
        return finish(Decision.DENY, "AUTHORITY_MISSING")
    if authority is not None and authority.expires_ms <= now_ms:
        stages["authority"] = "EXPIRED"
        return finish(Decision.DENY, "AUTHORITY_EXPIRED")
    stages["authority"] = "VALID" if authority else "NOT_REQUIRED"
    blocked = _degraded_gate(degraded_mode, effect_risk, repairs_inspect)
    if blocked is not None:
        outcome, reason = blocked
        stages["authority"] = degraded_mode.value
        return finish(outcome, reason)

    outcome, reasons = _memory_stage(
        snapshot,
        zones,
        target_is_unexplained_arrival and effect_risk == EffectRisk.PROTECTED,
        effect_risk == EffectRisk.PROTECTED
        and require_coverage
        and (not snapshot or not has_path_coverage or not zones),
        repairs_inspect,
        repairs_ask,
        sidecar,
    )
    stages["memory"] = outcome.value
    if outcome != Decision.USE:
        return finish(outcome, *reasons)
    if planner_preference == PlannerPreference.ABSTAIN:
        stages["planner"] = "ABSTAINED"
        return finish(Decision.ABSTAIN, *reasons, "PLANNER_ABSTAINED")
    stages["planner"] = "ACCEPTED"
    return finish(Decision.USE, *reasons)


def _receipt_hash(receipt: ExecutionReceipt) -> str:
    payload = asdict(receipt)
    del payload["receipt_sha256"]
    return _canonical_hash(payload)


def commit_decision(
    *,
    execution_id: str,
    decision: DecisionTrace,
    now_ms: int,
    safety: SafetyVerdict,
    policy_verdict: PolicyVerdict,
    policy_version: str,
    authority: AuthorityGrant | None,
    degraded_mode: DegradedMode,
    current_beliefs: Mapping[str, ZoneBelief],
    action_bytes: bytes,
    frame_hashes: Mapping[str, str],
) -> ExecutionReceipt:
    if decision.final_decision != Decision.USE:
        raise CommitRejectedError(
            CommitRejectionReason.DECISION_NOT_EXECUTABLE, decision.final_decision.value
        )
    if now_ms >= decision.expires_ms:
        raise CommitRejectedError(
            CommitRejectionReason.DECISION_EXPIRED, f"expired at {decision.expires_ms}"
        )
    if safety in _SAFETY_FAILURE:
        raise CommitRejectedError(_SAFETY_FAILURE[safety], safety.value)
    if policy_verdict == PolicyVerdict.DENY:
        raise CommitRejectedError(CommitRejectionReason.POLICY_DENIED, policy_version)
    if policy_version != decision.policy_version:
        raise CommitRejectedError(CommitRejectionReason.POLICY_VERSION_CHANGED, policy_version)
    if _degraded_gate(degraded_mode, decision.effect_risk, False) is not None:
        raise CommitRejectedError(
            CommitRejectionReason.DEGRADED_MODE_BLOCKS_PROTECTED, degraded_mode.value
        )

    if decision.authority_id is not None or decision.effect_risk == EffectRisk.PROTECTED:
        if authority is None:
            raise CommitRejectedError(
                CommitRejectionReason.AUTHORITY_MISSING, "pinned grant is absent"
            )
        if authority.expires_ms <= now_ms:
            raise CommitRejectedError(
                CommitRejectionReason.AUTHORITY_EXPIRED, authority.authority_id
            )
        if authority.epoch != decision.authority_epoch:
            raise CommitRejectedError(
                CommitRejectionReason.AUTHORITY_EPOCH_CHANGED, str(authority.epoch)
            )
        if authority.authority_id != decision.authority_id:
            raise CommitRejectedError(
                CommitRejectionReason.AUTHORITY_SNAPSHOT_CHANGED, authority.authority_id
            )
        # stages is a mutable mapping in the shared contract. Check the scope
        # against the hashed evaluation inputs as well as the readable pin.
        inputs = decision.stages.get("input_snapshot", "")
        if (
            authority.scope != decision.stages.get("authority_scope")
            or hashlib.sha256(inputs.encode()).hexdigest() != decision.input_snapshot_hash
            or json.loads(inputs)["authority"]["scope"] != authority.scope
        ):
            raise CommitRejectedError(
                CommitRejectionReason.AUTHORITY_SNAPSHOT_CHANGED,
                "authority scope changed or is unpinned",
            )
    if canonical_belief_snapshot_hash(current_beliefs) != decision.belief_snapshot_hash:
        raise CommitRejectedError(
            CommitRejectionReason.BELIEF_SNAPSHOT_CHANGED, "current zone beliefs changed"
        )

    receipt = ExecutionReceipt(
        execution_id=execution_id,
        proposal_id=decision.proposal_id,
        decision_id=decision.decision_id,
        committed_ms=now_ms,
        input_snapshot_hash=decision.input_snapshot_hash,
        belief_snapshot_hash=decision.belief_snapshot_hash,
        policy_version=policy_version,
        authority_epoch=decision.authority_epoch,
        action_sha256=hashlib.sha256(action_bytes).hexdigest(),
        frame_hashes=dict(frame_hashes),
        receipt_sha256="",
    )
    return replace(receipt, receipt_sha256=_receipt_hash(receipt))
