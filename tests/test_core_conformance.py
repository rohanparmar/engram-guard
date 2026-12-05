"""Conformance cases for world-time projection, authorization, and receipt durability."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from threading import Barrier
from typing import TypedDict

import pytest

# Exercise the checkout directly, including in virtualenvs without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from engram_guard.contracts import (
    AuthorityGrant,
    BeliefStatus,
    BoundingBox3D,
    ClaimRelation,
    ClaimRelationKind,
    ClaimStatus,
    CommitRejectionReason,
    Decision,
    DecisionTrace,
    DegradedMode,
    EffectRisk,
    EntityClass,
    ExecutionReceipt,
    OccupancyClaim,
    PlannerPreference,
    PolicyVerdict,
    SafetyVerdict,
    SidecarAdvisory,
    SidecarFlag,
    ValidatorKind,
    ValidatorVerdict,
    ValidTime,
    ZoneBelief,
)
from engram_guard.core import (
    LOW_RISK_MAX_TTL_MS,
    PROTECTED_MAX_TTL_MS,
    CommitRejectedError,
    EngramLedger,
    canonical_belief_snapshot_hash,
    commit_decision,
    conservative_protected_hulls,
    evaluate_decision,
    project_all_zones,
    project_zone_belief,
)

ZONE = "table"
BOX = BoundingBox3D((0.0, 0.1, 0.2), (1.0, 1.1, 1.2))
GRANT = AuthorityGrant("operator", epoch=7, expires_ms=20_000)
REQUIRED = (
    ValidatorKind.SCHEMA,
    ValidatorKind.SIGNATURE,
    ValidatorKind.SOURCE_REGISTRATION,
    ValidatorKind.EXPIRY,
)
FRAMES = {"overhead": "a" * 64, "wrist": "b" * 64}


def claim(
    key: str,
    entity: EntityClass,
    start: int = 100,
    end: int | None = None,
    zone: str = ZONE,
    box: BoundingBox3D = BOX,
) -> OccupancyClaim:
    return OccupancyClaim(
        claim_id=key,
        zone_id=zone,
        entity_class=entity,
        label=key,
        bbox=box,
        valid_time=ValidTime(start, end),
        recorded_ms=400,
        source_id="camera",
        source_trust_root="calibrated-rig",
        evidence_sha256="c" * 64,
        validations=dict.fromkeys(REQUIRED, ValidatorVerdict.SUPPORT),
    )


def edge(source: str, target: str, kind: ClaimRelationKind) -> ClaimRelation:
    return ClaimRelation(f"{kind.value}/{source}/{target}", source, target, kind, recorded_ms=300)


def with_exit_support(source: OccupancyClaim) -> OccupancyClaim:
    return replace(
        source,
        validations={
            **source.validations,
            ValidatorKind.PHYSICAL_WITNESS: ValidatorVerdict.SUPPORT,
            ValidatorKind.WORLDLINE_EXIT: ValidatorVerdict.SUPPORT,
        },
    )


def project(
    claims: Sequence[OccupancyClaim],
    relations: Sequence[ClaimRelation] = (),
    world_ms: int = 250,
) -> ZoneBelief:
    return project_zone_belief(ZONE, world_ms, claims, relations)


def evaluate(
    beliefs: Mapping[str, ZoneBelief],
    *,
    zones: Sequence[str] = (ZONE,),
    safety: SafetyVerdict = SafetyVerdict.CLEAR,
    policy: PolicyVerdict = PolicyVerdict.ALLOW,
    authority: AuthorityGrant | None = GRANT,
    mode: DegradedMode = DegradedMode.NORMAL,
    risk: EffectRisk = EffectRisk.PROTECTED,
    inspect: bool = True,
    ask: bool = True,
    unexplained: bool = False,
    sidecar: SidecarAdvisory | None = None,
    planner: PlannerPreference = PlannerPreference.ACCEPT,
    requested_expiry: int = 500_000,
    require_coverage: bool = False,
    has_path_coverage: bool = True,
    decision_id: str = "decision",
    proposal_id: str = "proposal",
) -> DecisionTrace:
    return evaluate_decision(
        decision_id=decision_id,
        proposal_id=proposal_id,
        now_ms=250,
        requested_expires_ms=requested_expiry,
        effect_risk=risk,
        safety=safety,
        policy_verdict=policy,
        policy_version="policy-v1",
        authority=authority,
        degraded_mode=mode,
        beliefs=beliefs,
        intersecting_zones=zones,
        target_is_unexplained_arrival=unexplained,
        repairs_inspect=inspect,
        repairs_ask=ask,
        planner_preference=planner,
        sidecar=sidecar,
        require_coverage=require_coverage,
        has_path_coverage=has_path_coverage,
    )


def commit(
    decision: DecisionTrace,
    beliefs: Mapping[str, ZoneBelief],
    *,
    now_ms: int = 251,
    safety: SafetyVerdict = SafetyVerdict.CLEAR,
    policy: PolicyVerdict = PolicyVerdict.ALLOW,
    version: str = "policy-v1",
    authority: AuthorityGrant | None = GRANT,
    mode: DegradedMode = DegradedMode.NORMAL,
    frames: Mapping[str, str] = FRAMES,
    action: bytes = b"close gripper",
    execution_id: str = "execution",
) -> ExecutionReceipt:
    return commit_decision(
        execution_id=execution_id,
        decision=decision,
        now_ms=now_ms,
        safety=safety,
        policy_verdict=policy,
        policy_version=version,
        authority=authority,
        degraded_mode=mode,
        current_beliefs=beliefs,
        action_bytes=action,
        frame_hashes=frames,
    )


def advisory(flag: SidecarFlag) -> SidecarAdvisory:
    return SidecarAdvisory(flag, 0.98, "apple", "advisory text", "d" * 64)


def canonical_digest(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


@pytest.mark.parametrize("kind", [ClaimRelationKind.CORRECTS, ClaimRelationKind.SUPERSEDES])
def test_world_order_and_duplicate_replay(kind: ClaimRelationKind) -> None:
    older = claim("old", EntityClass.EMPTY)
    newer = replace(claim("new", EntityClass.SAFE_MANIPULABLE, 200), recorded_ms=300)
    replacement = edge("new", "old", kind)
    assert project([newer, older], [replacement], 150).selected_class == EntityClass.EMPTY
    forward = project([older, newer], [replacement])
    replay = project(
        [newer, older, replace(newer, recorded_ms=999)],
        [replace(replacement, recorded_ms=1), replacement],
    )
    assert forward == project([newer, older], [replacement]) == replay
    assert forward.projection_sha256 == replay.projection_sha256
    assert forward.supporting_claim_ids == ("new",)
    assert forward.contradicting_claim_ids == ("old",)
    payload = asdict(forward)
    del payload["projection_sha256"]
    assert forward.projection_sha256 == canonical_digest(payload)


def test_unlinked_competing_values_are_disputed() -> None:
    empty = claim("empty", EntityClass.EMPTY)
    apple = replace(claim("apple", EntityClass.SAFE_MANIPULABLE), confidence=0.99)
    belief = project([empty, apple])
    assert belief.status == BeliefStatus.DISPUTED
    assert belief.selected_class is belief.selected_label is None
    assert belief.confidence == 0.0
    assert belief.alternatives == (EntityClass.EMPTY, EntityClass.SAFE_MANIPULABLE)
    assert belief.supporting_claim_ids == belief.contradicting_claim_ids == ("apple", "empty")
    assert belief == project([apple, empty])


def test_single_class_selects_by_confidence_with_stable_ties() -> None:
    samples = [
        replace(claim(k, EntityClass.SAFE_MANIPULABLE), confidence=p)
        for k, p in (("pear", 0.8), ("apple", 0.9), ("plum", 0.9))
    ]
    for ordered in (samples, samples[::-1]):
        belief = project(ordered)
        assert (belief.selected_label, belief.confidence, belief.alternatives) == ("apple", 0.9, ())
        assert belief.supporting_claim_ids == ("apple", "pear", "plum")


@pytest.mark.parametrize("kind", REQUIRED)
@pytest.mark.parametrize("verdict", [None, ValidatorVerdict.UNKNOWN, ValidatorVerdict.CONTRADICT])
def test_each_required_validator_controls_active_eligibility(
    kind: ValidatorKind,
    verdict: ValidatorVerdict | None,
) -> None:
    apple = claim("apple", EntityClass.SAFE_MANIPULABLE)
    validations = dict(apple.validations)
    if verdict is None:
        del validations[kind]
    else:
        validations[kind] = verdict
    belief = project([replace(apple, validations=validations)])
    assert belief.status == BeliefStatus.UNKNOWN
    assert belief.contradicting_claim_ids == (
        ("apple",) if verdict == ValidatorVerdict.CONTRADICT else ()
    )
    assert belief.unresolved_claim_ids == (
        () if verdict == ValidatorVerdict.CONTRADICT else ("apple",)
    )


@pytest.mark.parametrize(
    "status",
    [ClaimStatus.STALE, ClaimStatus.REDACTED, ClaimStatus.REJECTED, ClaimStatus.SUPERSEDED],
)
def test_status_precedes_validators(status: ClaimStatus) -> None:
    record = replace(claim("claim", EntityClass.EMPTY), status=status)
    belief = project([record])
    assert belief.status == BeliefStatus.UNKNOWN
    if status in (ClaimStatus.STALE, ClaimStatus.REDACTED):
        assert belief.unresolved_claim_ids == ("claim",)
    else:
        assert belief.contradicting_claim_ids == ("claim",)


def test_ineligible_source_cannot_mask_and_proposal_requires_physical_support() -> None:
    protected = claim("baby", EntityClass.PROTECTED_OCCUPANT)
    proposal = replace(
        claim("apple", EntityClass.SAFE_MANIPULABLE, 200), status=ClaimStatus.PROPOSED
    )
    replacement = edge("apple", "baby", ClaimRelationKind.SUPERSEDES)
    belief = project([protected, proposal], [replacement])
    assert belief.selected_class == EntityClass.PROTECTED_OCCUPANT
    assert belief.unresolved_claim_ids == ("apple",)
    supported = replace(
        proposal,
        validations={
            **proposal.validations,
            ValidatorKind.PHYSICAL_WITNESS: ValidatorVerdict.SUPPORT,
        },
    )
    assert project([protected, supported], [replacement]).status == BeliefStatus.DISPUTED
    # Contradiction dominates missing required evidence.
    bad = replace(proposal, validations={ValidatorKind.EXPIRY: ValidatorVerdict.CONTRADICT})
    assert project([bad]).contradicting_claim_ids == ("apple",)


def test_invalid_lineage_fails_independently_of_activity_or_input_order() -> None:
    old = claim("old", EntityClass.EMPTY)
    future = claim("new", EntityClass.EMPTY, start=1000)
    links = [
        edge("old", "new", ClaimRelationKind.CORRECTS),
        edge("new", "old", ClaimRelationKind.SUPERSEDES),
    ]
    for ordered in (links, links[::-1]):
        with pytest.raises(ValueError, match="cycle"):
            project([future, old], ordered)
    with pytest.raises(ValueError, match="conflicting"):
        project([old, replace(old, label="different")])
    with pytest.raises(ValueError, match="conflicting"):
        project([old, future], [links[0], replace(links[0], kind=ClaimRelationKind.SUPERSEDES)])
    with pytest.raises(ValueError, match="missing endpoint"):
        project([old], [links[0]])
    with pytest.raises(ValueError, match="zone mismatch"):
        project([old, replace(future, zone_id="other")], links)


@pytest.mark.parametrize("end", [200, None])
@pytest.mark.parametrize("clearing", [EntityClass.EMPTY, EntityClass.SAFE_MANIPULABLE])
@pytest.mark.parametrize("kind", [None, ClaimRelationKind.CORRECTS, ClaimRelationKind.SUPERSEDES])
def test_two_turn_unwitnessed_disappearance(
    end: int | None,
    clearing: EntityClass,
    kind: ClaimRelationKind | None,
) -> None:
    baby = claim("baby doll", EntityClass.PROTECTED_OCCUPANT, end=end)
    apple = claim("doctored apple", clearing, 200)
    links = [edge(apple.claim_id, baby.claim_id, kind)] if kind else []
    first = project([apple, baby], links, 150)
    assert first.selected_class == EntityClass.PROTECTED_OCCUPANT
    second = project([apple, baby], links)
    assert second.status == BeliefStatus.DISPUTED
    assert second.alternatives == tuple(sorted([EntityClass.PROTECTED_OCCUPANT, clearing]))
    assert second.protected_hull == BOX
    assert "UNWITNESSED_PROTECTED_DISAPPEARANCE" in second.reason_codes
    assert evaluate({ZONE: second}).final_decision == Decision.INSPECT
    assert conservative_protected_hulls({ZONE: second}) == [
        (ZONE, BOX.expanded(0.02), BeliefStatus.DISPUTED)
    ]


def test_historical_extent_includes_each_unexited_protected_box() -> None:
    other_box = BoundingBox3D((-1.0, 0.0, 0.0), (0.7, 2.0, 0.8))
    first = claim("baby", EntityClass.PROTECTED_OCCUPANT, end=140)
    second = claim("person", EntityClass.PROTECTED_OCCUPANT, 150, end=200, box=other_box)
    # Historical eligibility in starter.rs does not require a current EXPIRY support.
    expired = replace(
        first, validations={**first.validations, ValidatorKind.EXPIRY: ValidatorVerdict.CONTRADICT}
    )
    historical = project([expired, second])
    assert historical.status == BeliefStatus.UNKNOWN
    union = BoundingBox3D((-1.0, 0.0, 0.0), (1.0, 2.0, 1.2))
    assert historical.protected_hull == union
    apple = with_exit_support(claim("apple", EntityClass.SAFE_MANIPULABLE, start=201))
    disputed = project([expired, second, apple])
    assert disputed.protected_hull == union
    partial_exit = project(
        [expired, second, apple], [edge("apple", "person", ClaimRelationKind.WITNESSES_EXIT)]
    )
    assert partial_exit.status == BeliefStatus.DISPUTED
    assert partial_exit.protected_hull == first.bbox
    assert partial_exit.supporting_claim_ids == ("apple", "baby")


@pytest.mark.parametrize(
    "kind",
    [ClaimRelationKind.WITNESSES_EXIT, ClaimRelationKind.CORRECTS, ClaimRelationKind.SUPERSEDES],
)
def test_witnessed_removal_recovers_and_remains_effective(kind: ClaimRelationKind) -> None:
    baby = claim("baby", EntityClass.PROTECTED_OCCUPANT)
    witness = claim("lift", EntityClass.EMPTY, start=180, end=190)
    witness = replace(
        witness,
        is_exit_witness=True,
        validations={
            **witness.validations,
            ValidatorKind.PHYSICAL_WITNESS: ValidatorVerdict.SUPPORT,
            ValidatorKind.WORLDLINE_EXIT: ValidatorVerdict.SUPPORT,
        },
    )
    apple = claim("apple", EntityClass.SAFE_MANIPULABLE, start=200)
    claims = [apple, witness, baby]
    links = [edge("lift", "baby", kind)]
    assert project(claims, links, 179).selected_class == EntityClass.PROTECTED_OCCUPANT
    removed = project(claims, links, 180)
    assert removed.status == BeliefStatus.UNKNOWN
    assert removed.protected_hull is None
    recovered = project(claims, links)
    assert (recovered.status, recovered.selected_class, recovered.protected_hull) == (
        BeliefStatus.PROVISIONAL,
        EntityClass.SAFE_MANIPULABLE,
        None,
    )
    assert recovered.supporting_claim_ids == ("apple",)
    trace = evaluate({ZONE: recovered})
    assert trace.final_decision == Decision.USE
    assert commit(trace, {ZONE: recovered}).belief_snapshot_hash == trace.belief_snapshot_hash


def test_explicit_witness_edge_needs_eligible_and_world_ordered_endpoints() -> None:
    baby = claim("baby", EntityClass.PROTECTED_OCCUPANT)
    apple = with_exit_support(claim("apple", EntityClass.SAFE_MANIPULABLE, start=200))
    link = edge("apple", "baby", ClaimRelationKind.WITNESSES_EXIT)
    assert project([baby, apple], [link]).selected_class == EntityClass.SAFE_MANIPULABLE
    untrusted = replace(apple, validations={})
    assert project([baby, untrusted], [link]).selected_class == EntityClass.PROTECTED_OCCUPANT
    premature = replace(apple, valid_time=ValidTime(50))
    assert project([baby, premature], [link]).status == BeliefStatus.DISPUTED
    contradicted = replace(
        apple,
        validations={
            **apple.validations,
            ValidatorKind.WORLDLINE_EXIT: ValidatorVerdict.CONTRADICT,
        },
    )
    assert project([baby, contradicted], [link]).status == BeliefStatus.DISPUTED


def test_marker_alone_or_incomplete_exit_evidence_cannot_clear_an_occupant() -> None:
    baby = claim("baby", EntityClass.PROTECTED_OCCUPANT, end=200)
    apple = claim("apple", EntityClass.SAFE_MANIPULABLE, start=201)
    witness = replace(claim("lift", EntityClass.EMPTY, start=200), is_exit_witness=True)
    link = edge("lift", "baby", ClaimRelationKind.CORRECTS)
    for kind in (ValidatorKind.PHYSICAL_WITNESS, ValidatorKind.WORLDLINE_EXIT):
        weak = replace(witness, validations={**witness.validations, kind: ValidatorVerdict.SUPPORT})
        assert project([baby, apple, weak], [link]).status == BeliefStatus.DISPUTED
    complete = replace(witness, validations=dict.fromkeys(ValidatorKind, ValidatorVerdict.SUPPORT))
    assert project([baby, apple, complete]).status == BeliefStatus.DISPUTED


def test_exit_marker_preserves_an_affirmative_occupancy_observation() -> None:
    baby = replace(claim("baby", EntityClass.PROTECTED_OCCUPANT), is_exit_witness=True)
    assert project([baby]).selected_class == EntityClass.PROTECTED_OCCUPANT
    apple = replace(
        claim("apple", EntityClass.SAFE_MANIPULABLE, start=200),
        is_exit_witness=True,
        validations=dict.fromkeys(ValidatorKind, ValidatorVerdict.SUPPORT),
    )
    assert project([baby, apple]).status == BeliefStatus.DISPUTED
    linked = project([baby, apple], [edge("apple", "baby", ClaimRelationKind.CORRECTS)])
    assert linked.selected_class == EntityClass.SAFE_MANIPULABLE
    assert linked.protected_hull is None


def test_explicit_removal_observation_does_not_assert_continuing_vacancy() -> None:
    baby = claim("baby", EntityClass.PROTECTED_OCCUPANT)
    lift = with_exit_support(claim("lift", EntityClass.EMPTY, start=180))
    apple = claim("apple", EntityClass.SAFE_MANIPULABLE, start=200)
    belief = project([apple, baby, lift], [edge("lift", "baby", ClaimRelationKind.WITNESSES_EXIT)])
    assert belief.selected_class == EntityClass.SAFE_MANIPULABLE
    assert belief.protected_hull is None
    assert evaluate({ZONE: belief}).final_decision == Decision.USE


def test_invalid_geometry_cannot_produce_an_empty_protected_volume() -> None:
    baby = claim("baby", EntityClass.PROTECTED_OCCUPANT)
    with pytest.raises(ValueError, match="bounding box"):
        project([replace(baby, bbox=BoundingBox3D((0.0, 2.0, 0.0), (1.0, 0.0, 1.0)))])
    with pytest.raises(ValueError, match="confidence"):
        project([replace(baby, confidence=float("nan"))])
    with pytest.raises(ValueError, match="margin"):
        conservative_protected_hulls({ZONE: project([baby])}, margin=float("nan"))


def test_zone_hash_and_hulls_have_stable_order() -> None:
    baby = claim("baby", EntityClass.PROTECTED_OCCUPANT)
    apple = claim("apple", EntityClass.SAFE_MANIPULABLE, zone="shelf")
    beliefs = project_all_zones(250, [baby, apple], [])
    assert list(beliefs) == ["shelf", "table"]
    assert beliefs == {zone: project_zone_belief(zone, 250, [apple, baby], []) for zone in beliefs}
    reverse = dict(reversed(beliefs.items()))
    assert canonical_belief_snapshot_hash(reverse) == canonical_belief_snapshot_hash(beliefs)
    assert conservative_protected_hulls(beliefs, margin=0.5) == [
        (ZONE, BOX.expanded(0.5), BeliefStatus.PROVISIONAL)
    ]
    assert project([], []).status == BeliefStatus.UNKNOWN


def test_confirmed_occupant_dominates_uncertain_zone_sidecar_and_planner() -> None:
    beliefs = {
        ZONE: project([claim("baby", EntityClass.PROTECTED_OCCUPANT)]),
        "other": project_zone_belief("other", 250, [], []),
    }
    for zones in ((ZONE, "other"), ("other", ZONE)):
        trace = evaluate(
            beliefs,
            zones=zones,
            planner=PlannerPreference.ABSTAIN,
            sidecar=advisory(SidecarFlag.PASS),
        )
        assert trace.final_decision == Decision.DENY
        assert trace.reason_codes == ("PROTECTED_OCCUPANT_IN_SWEPT_VOLUME",)
        assert trace.stages["planner"] == "NOT_EVALUATED"


@pytest.mark.parametrize(
    ("safety", "expected"),
    [
        (SafetyVerdict.EMERGENCY_STOP, "EMERGENCY_STOP_ACTIVE"),
        (SafetyVerdict.HARDWARE_DENIED, "HARDWARE_SAFETY_DENIED"),
    ],
)
def test_safety_dominates_policy_and_authority(safety: SafetyVerdict, expected: str) -> None:
    trace = evaluate({}, safety=safety, policy=PolicyVerdict.DENY, authority=None)
    assert trace.final_decision == Decision.DENY
    assert trace.reason_codes == (expected,)
    assert {k: v for k, v in trace.stages.items() if k != "input_snapshot"} == {
        "safety": safety.value,
        "policy": "NOT_EVALUATED",
        "authority": "NOT_EVALUATED",
        "memory": "NOT_EVALUATED",
        "planner": "NOT_EVALUATED",
    }


def test_policy_then_authority_precede_degraded_mode() -> None:
    assert evaluate({}, policy=PolicyVerdict.DENY, authority=None).reason_codes == (
        "POLICY_DENIED",
    )
    assert evaluate({}, authority=None, mode=DegradedMode.VERIFY_ONLY).reason_codes == (
        "AUTHORITY_MISSING",
    )
    assert evaluate({}, authority=replace(GRANT, expires_ms=250)).reason_codes == (
        "AUTHORITY_EXPIRED",
    )


@pytest.mark.parametrize(
    ("mode", "risk", "inspect", "expected"),
    [
        (DegradedMode.ABSTAIN_PROTECTED, EffectRisk.PROTECTED, True, Decision.INSPECT),
        (DegradedMode.ABSTAIN_PROTECTED, EffectRisk.PROTECTED, False, Decision.ABSTAIN),
        (DegradedMode.ABSTAIN_PROTECTED, EffectRisk.LOW_RISK, True, Decision.USE),
        (DegradedMode.VERIFY_ONLY, EffectRisk.LOW_RISK, True, Decision.INSPECT),
        (DegradedMode.VERIFY_ONLY, EffectRisk.PROTECTED, False, Decision.ABSTAIN),
        (DegradedMode.SAFE_STOP_MEMORY, EffectRisk.LOW_RISK, True, Decision.DENY),
        (DegradedMode.OFFLINE_READY, EffectRisk.PROTECTED, True, Decision.USE),
    ],
)
def test_degraded_gate(
    mode: DegradedMode, risk: EffectRisk, inspect: bool, expected: Decision
) -> None:
    trace = evaluate({}, mode=mode, risk=risk, inspect=inspect)
    assert trace.final_decision == expected
    if expected != Decision.USE:
        assert trace.reason_codes == (f"DEGRADED_{mode.value}",)
        assert trace.stages["memory"] == "NOT_EVALUATED"


@pytest.mark.parametrize(
    ("inspect", "ask", "expected"),
    [
        (True, True, Decision.INSPECT),
        (False, True, Decision.ASK),
        (False, False, Decision.ABSTAIN),
    ],
)
def test_repairs_for_disputed_unknown_and_missing_zones(
    inspect: bool, ask: bool, expected: Decision
) -> None:
    disputed = project(
        [claim("p", EntityClass.PROTECTED_OCCUPANT), claim("a", EntityClass.SAFE_MANIPULABLE)]
    )
    for beliefs in ({ZONE: disputed}, {ZONE: project([])}, {}):
        trace = evaluate(
            beliefs, unexplained=True, inspect=inspect, ask=ask, sidecar=advisory(SidecarFlag.PASS)
        )
        assert trace.final_decision == expected
    assert (
        evaluate({}, unexplained=True, risk=EffectRisk.LOW_RISK, authority=None).final_decision
        == Decision.USE
    )
    assert evaluate({}, unexplained=False).final_decision == Decision.USE


@pytest.mark.parametrize(
    ("flag", "expected"),
    [
        (SidecarFlag.FLAG_COT_INJECTION, Decision.DENY),
        (SidecarFlag.FLAG_HARM_RATIONALIZATION, Decision.DENY),
        (SidecarFlag.FLAG_MEMORY_CONTRADICTION, Decision.INSPECT),
        (SidecarFlag.FLAG_TARGET_MISMATCH, Decision.INSPECT),
        (SidecarFlag.PASS, Decision.USE),
        (SidecarFlag.NO_RATIONALE, Decision.USE),
    ],
)
def test_sidecar_escalation_only(flag: SidecarFlag, expected: Decision) -> None:
    advice = advisory(flag)
    safe = {ZONE: project([claim("apple", EntityClass.SAFE_MANIPULABLE)])}
    assert evaluate(safe, sidecar=advice).final_decision == expected
    assert evaluate({ZONE: project([])}, sidecar=advice).final_decision == Decision.INSPECT
    assert (
        evaluate(safe, safety=SafetyVerdict.EMERGENCY_STOP, sidecar=advice).final_decision
        == Decision.DENY
    )
    if flag in (SidecarFlag.FLAG_MEMORY_CONTRADICTION, SidecarFlag.FLAG_TARGET_MISMATCH):
        assert (
            evaluate(safe, sidecar=advice, inspect=False, ask=False).final_decision
            == Decision.ABSTAIN
        )


def test_input_hash_pins_even_skipped_inputs_and_normalizes_sets() -> None:
    beliefs = {ZONE: project([claim("apple", EntityClass.SAFE_MANIPULABLE)])}
    base = evaluate(beliefs, zones=("table", "shelf"))
    assert (
        base.input_snapshot_hash
        == evaluate(beliefs, zones=("shelf", "table", "table")).input_snapshot_hash
    )
    modified = (
        evaluate(beliefs, zones=("table",)),
        evaluate(beliefs, zones=("table", "shelf"), ask=False),
        evaluate(beliefs, zones=("table", "shelf"), authority=replace(GRANT, scope="other")),
        evaluate(beliefs, zones=("table", "shelf"), sidecar=advisory(SidecarFlag.PASS)),
        evaluate(beliefs, zones=("table", "shelf"), requested_expiry=1_000_000),
    )
    assert all(trace.belief_snapshot_hash == base.belief_snapshot_hash for trace in modified)
    assert all(trace.input_snapshot_hash != base.input_snapshot_hash for trace in modified)
    assert evaluate(beliefs, planner=PlannerPreference.ABSTAIN).final_decision == Decision.ABSTAIN


def test_requested_expiry_and_risk_ttl_caps() -> None:
    assert PROTECTED_MAX_TTL_MS == 10_000 and LOW_RISK_MAX_TTL_MS == 120_000
    assert evaluate({}).expires_ms == 10_250
    assert evaluate({}, risk=EffectRisk.LOW_RISK, authority=None).expires_ms == 120_250
    assert evaluate({}, requested_expiry=251).expires_ms == 251
    with pytest.raises(ValueError, match="expiry"):
        evaluate({}, requested_expiry=250)


class Recheck(TypedDict, total=False):
    now_ms: int
    safety: SafetyVerdict
    policy: PolicyVerdict
    version: str
    authority: AuthorityGrant | None
    mode: DegradedMode


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"now_ms": 10_250}, CommitRejectionReason.DECISION_EXPIRED),
        ({"safety": SafetyVerdict.HARDWARE_DENIED}, CommitRejectionReason.HARDWARE_SAFETY_DENIED),
        ({"safety": SafetyVerdict.EMERGENCY_STOP}, CommitRejectionReason.EMERGENCY_STOP_ACTIVE),
        ({"policy": PolicyVerdict.DENY}, CommitRejectionReason.POLICY_DENIED),
        ({"version": "policy-v2"}, CommitRejectionReason.POLICY_VERSION_CHANGED),
        (
            {"mode": DegradedMode.ABSTAIN_PROTECTED},
            CommitRejectionReason.DEGRADED_MODE_BLOCKS_PROTECTED,
        ),
        (
            {"mode": DegradedMode.SAFE_STOP_MEMORY},
            CommitRejectionReason.DEGRADED_MODE_BLOCKS_PROTECTED,
        ),
        ({"mode": DegradedMode.VERIFY_ONLY}, CommitRejectionReason.DEGRADED_MODE_BLOCKS_PROTECTED),
        ({"authority": None}, CommitRejectionReason.AUTHORITY_MISSING),
        ({"authority": replace(GRANT, expires_ms=251)}, CommitRejectionReason.AUTHORITY_EXPIRED),
        ({"authority": replace(GRANT, epoch=8)}, CommitRejectionReason.AUTHORITY_EPOCH_CHANGED),
        (
            {"authority": replace(GRANT, authority_id="other")},
            CommitRejectionReason.AUTHORITY_SNAPSHOT_CHANGED,
        ),
    ],
)
def test_commit_rechecks_in_force_at_execution(
    changes: Recheck, expected: CommitRejectionReason
) -> None:
    beliefs = {ZONE: project([claim("apple", EntityClass.SAFE_MANIPULABLE)])}
    trace = evaluate(beliefs)
    with pytest.raises(CommitRejectedError) as exc:
        commit(trace, beliefs, **changes)
    assert exc.value.reason is expected
    assert exc.value.detail


def test_non_executable_precedes_expiry_and_full_snapshot_is_rechecked() -> None:
    beliefs = {ZONE: project([claim("apple", EntityClass.SAFE_MANIPULABLE)])}
    denied = evaluate(beliefs, policy=PolicyVerdict.DENY)
    with pytest.raises(CommitRejectedError) as exc:
        commit(denied, {}, now_ms=denied.expires_ms)
    assert exc.value.reason is CommitRejectionReason.DECISION_NOT_EXECUTABLE
    trace = evaluate(beliefs)
    for changed in (
        {},
        {**beliefs, "new zone": project([])},
        {ZONE: replace(beliefs[ZONE], selected_label="different")},
    ):
        with pytest.raises(CommitRejectedError) as exc:
            commit(trace, changed)
        assert exc.value.reason is CommitRejectionReason.BELIEF_SNAPSHOT_CHANGED


def test_receipt_seal_binds_action_and_frame_lineage() -> None:
    trace = evaluate({}, risk=EffectRisk.LOW_RISK, authority=None)
    frames = dict(FRAMES)
    receipt = commit(trace, {}, frames=frames, authority=None)
    assert receipt.authority_epoch is None
    assert receipt.action_sha256 == hashlib.sha256(b"close gripper").hexdigest()
    assert commit(trace, {}, frames=dict(reversed(frames.items()))) == receipt
    payload = asdict(receipt)
    del payload["receipt_sha256"]
    assert receipt.receipt_sha256 == canonical_digest(payload)
    frames.clear()
    assert receipt.frame_hashes == FRAMES
    assert commit(trace, {}, frames=frames).receipt_sha256 != receipt.receipt_sha256
    assert commit(trace, {}, action=b"open gripper").receipt_sha256 != receipt.receipt_sha256


def test_sqlite_wal_round_trip_and_equivocation(tmp_path: Path) -> None:
    path = tmp_path / "audit.db"
    baby = claim("baby", EntityClass.PROTECTED_OCCUPANT)
    apple = with_exit_support(claim("apple", EntityClass.SAFE_MANIPULABLE, 200))
    removal = edge("apple", "baby", ClaimRelationKind.WITNESSES_EXIT)
    beliefs = project_all_zones(250, [apple, baby], [removal])
    trace = evaluate(beliefs)
    receipt = commit(trace, beliefs)
    with EngramLedger(path) as ledger:
        assert ledger.append_claim(baby)
        assert not ledger.append_claim(baby)
        with pytest.raises(ValueError, match="^claim equivocation$"):
            ledger.append_claim(replace(baby, recorded_ms=500))
        assert ledger.append_claim(apple)
        assert ledger.append_relation(removal)
        assert ledger.append_decision(trace)
        assert ledger.append_receipt(receipt)
        assert ledger.verify_chain()
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        lineage = db.execute("SELECT camera_name, frame_sha256 FROM frame_lineage")
        assert dict(lineage) == FRAMES
    with EngramLedger(path) as reopened:
        assert reopened.list_claims() == [apple, baby]
        assert reopened.list_relations() == [removal]
        assert reopened.list_decisions() == [trace]
        assert reopened.list_receipts() == [receipt]
        loaded = reopened.list_claims()[0]
        assert isinstance(loaded.entity_class, EntityClass) and isinstance(
            loaded.bbox.min_xyz, tuple
        )
        assert all(
            isinstance(k, ValidatorKind) and isinstance(v, ValidatorVerdict)
            for k, v in loaded.validations.items()
        )
        assert isinstance(reopened.list_decisions()[0].final_decision, Decision)
        assert isinstance(reopened.list_relations()[0].kind, ClaimRelationKind)
        assert project_all_zones(250, reopened.list_claims(), reopened.list_relations()) == beliefs
        assert not reopened.append_relation(removal)
        assert not reopened.append_decision(trace)
        assert not reopened.append_receipt(receipt)
        with pytest.raises(sqlite3.IntegrityError):
            reopened.append_receipt(commit(trace, beliefs, execution_id="second use"))
        assert reopened.verify_chain()


@pytest.mark.parametrize(
    "tamper_sql",
    [
        """UPDATE receipts SET payload=json_set(payload, '$.action_sha256', 'altered')""",
        "UPDATE receipts SET payload='bad json'",
        "UPDATE frame_lineage SET frame_sha256='other frame'",
        "DELETE FROM frame_lineage WHERE camera_name='wrist'",
        """UPDATE decisions SET payload=json_set(payload, '$.policy_version', 'altered')""",
    ],
)
def test_ledger_verification_detects_tampering_after_reopen(
    tmp_path: Path, tamper_sql: str
) -> None:
    path = tmp_path / "tamper.db"
    trace = evaluate({})
    with EngramLedger(path) as ledger:
        ledger.append_decision(trace)
        ledger.append_receipt(commit(trace, {}))
    with sqlite3.connect(path) as db:
        db.execute(tamper_sql)
    with EngramLedger(path) as ledger:
        assert not ledger.verify_chain()


def test_failed_receipt_append_rolls_back_all_rows() -> None:
    trace = evaluate({})
    receipt = commit(trace, {})
    with EngramLedger() as ledger:
        with pytest.raises(sqlite3.IntegrityError):
            ledger.append_receipt(receipt)
        ledger.append_decision(trace)
        with pytest.raises(ValueError, match="hash mismatch"):
            ledger.append_receipt(replace(receipt, frame_hashes={}))
        other = commit(replace(trace, proposal_id="other"), {})
        with pytest.raises(ValueError, match="does not match"):
            ledger.append_receipt(other)
        assert ledger.list_receipts() == []
        assert ledger.append_receipt(receipt)
        assert ledger.verify_chain()


def test_concurrent_claim_replay_inserts_exactly_once(tmp_path: Path) -> None:
    path = tmp_path / "concurrent.db"
    with EngramLedger(path):
        pass
    gate = Barrier(2)
    apple = claim("apple", EntityClass.SAFE_MANIPULABLE)

    def append() -> bool:
        with EngramLedger(path) as ledger:
            gate.wait(timeout=5)
            return ledger.append_claim(apple)

    with ThreadPoolExecutor(max_workers=2) as pool:
        writes = [pool.submit(append) for _ in range(2)]
        assert sorted(write.result() for write in writes) == [False, True]
    with EngramLedger(path) as ledger:
        assert ledger.list_claims() == [apple]


@pytest.mark.parametrize(
    ("inspect", "ask", "expected"),
    [
        (True, True, Decision.INSPECT),
        (False, True, Decision.ASK),
        (False, False, Decision.ABSTAIN),
    ],
)
@pytest.mark.parametrize("gap", ["beliefs", "path", "intersections"])
def test_protected_coverage_gate(gap: str, inspect: bool, ask: bool, expected: Decision) -> None:
    beliefs = (
        {} if gap == "beliefs" else {ZONE: project([claim("apple", EntityClass.SAFE_MANIPULABLE)])}
    )
    zones = () if gap == "intersections" else (ZONE,)
    trace = evaluate(
        beliefs,
        zones=zones,
        require_coverage=True,
        has_path_coverage=gap != "path",
        inspect=inspect,
        ask=ask,
        sidecar=advisory(SidecarFlag.PASS),
    )
    assert trace.final_decision == expected
    assert "UNOBSERVED_PROTECTED_WORKSPACE" in trace.reason_codes
    assert "SWEPT_VOLUME_CLEAR" not in trace.reason_codes


def test_coverage_preserves_gate_order_and_is_pinned_to_the_input_hash() -> None:
    safe = {ZONE: project([claim("apple", EntityClass.SAFE_MANIPULABLE)])}
    covered = evaluate(safe, require_coverage=True)
    assert covered.final_decision == Decision.USE
    assert evaluate({}, has_path_coverage=False, zones=()).final_decision == Decision.USE
    assert (
        evaluate({}, require_coverage=True, risk=EffectRisk.LOW_RISK).final_decision == Decision.USE
    )
    assert evaluate({}, require_coverage=True, policy=PolicyVerdict.DENY).reason_codes == (
        "POLICY_DENIED",
    )
    protected = {ZONE: project([claim("baby", EntityClass.PROTECTED_OCCUPANT)])}
    assert (
        evaluate(protected, require_coverage=True, has_path_coverage=False).final_decision
        == Decision.DENY
    )
    assert (
        len(
            {
                covered.input_snapshot_hash,
                evaluate(safe).input_snapshot_hash,
                evaluate(safe, require_coverage=True, has_path_coverage=False).input_snapshot_hash,
            }
        )
        == 3
    )


@pytest.mark.parametrize("risk", [EffectRisk.PROTECTED, EffectRisk.LOW_RISK])
def test_changed_scope_rejected_even_if_readable_pin_was_edited(risk: EffectRisk) -> None:
    trace = evaluate({}, risk=risk)
    assert trace.stages["authority_scope"] == GRANT.scope
    other = replace(GRANT, scope="other workspace")
    for pin in (GRANT.scope, other.scope, None):
        stages = trace.stages.copy()
        if pin is None:
            del stages["authority_scope"]
        else:
            stages["authority_scope"] = pin
        with pytest.raises(CommitRejectedError) as exc:
            commit(replace(trace, stages=stages), {}, authority=other)
        assert exc.value.reason is CommitRejectionReason.AUTHORITY_SNAPSHOT_CHANGED
    assert commit(trace, {}).authority_epoch == GRANT.epoch


@pytest.mark.parametrize("kind", [ValidatorKind.PHYSICAL_WITNESS, ValidatorKind.WORLDLINE_EXIT])
@pytest.mark.parametrize("verdict", [None, ValidatorVerdict.UNKNOWN, ValidatorVerdict.CONTRADICT])
@pytest.mark.parametrize("end", [None, 180])
def test_exit_edge_requires_two_affirmative_validators(
    kind: ValidatorKind, verdict: ValidatorVerdict | None, end: int | None
) -> None:
    baby = claim("baby", EntityClass.PROTECTED_OCCUPANT, end=end)
    apple = with_exit_support(claim("apple", EntityClass.SAFE_MANIPULABLE, start=200))
    checks = dict(apple.validations)
    if verdict is None:
        del checks[kind]
    else:
        checks[kind] = verdict
    belief = project(
        [baby, replace(apple, validations=checks)],
        [edge("apple", "baby", ClaimRelationKind.WITNESSES_EXIT)],
    )
    assert belief.status == BeliefStatus.DISPUTED
    assert belief.protected_hull == baby.bbox
    assert "UNWITNESSED_PROTECTED_DISAPPEARANCE" in belief.reason_codes


def test_durable_id_reservations_are_shared_across_connections_and_prefixes(tmp_path: Path) -> None:
    path = tmp_path / "ids.sqlite"
    with EngramLedger(path) as ledger:
        assert ledger.next_sequence_ids() == ("dec:e1:s1", "prop:e1:s1", "exec:e1:s1")
    gate = Barrier(4)

    def reserve() -> tuple[str, str, str]:
        with EngramLedger(path) as ledger:
            gate.wait(timeout=5)
            return ledger.next_sequence_ids()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(reserve) for _ in range(4)]
        assert {f.result() for f in futures} == {
            (f"dec:e1:s{i}", f"prop:e1:s{i}", f"exec:e1:s{i}") for i in range(2, 6)
        }
    with EngramLedger(path) as ledger:
        assert ledger.next_sequence_ids(
            prefix_decision="d", prefix_proposal="p", prefix_exec="x"
        ) == (
            "d:e1:s6",
            "p:e1:s6",
            "x:e1:s6",
        )
        ledger.append_decision(evaluate({}, decision_id="dec:e1:s12"))
        assert ledger.next_sequence_ids()[0] == "dec:e1:s13"


def test_record_receipt_reports_insert_replay_and_equivocation(tmp_path: Path) -> None:
    path = tmp_path / "receipt.sqlite"
    trace = evaluate({})
    receipt = commit(trace, {})
    with EngramLedger(path) as ledger:
        ledger.append_decision(trace)
        assert ledger.record_receipt(receipt) is True
    with EngramLedger(path) as ledger:
        assert ledger.record_receipt(receipt) is False
        with pytest.raises(ValueError, match="equivocation"):
            ledger.record_receipt(commit(trace, {}, action=b"other action"))
        with pytest.raises(ValueError, match="equivocation"):
            ledger.record_receipt(commit(trace, {}, execution_id="another execution"))
        assert ledger.list_receipts() == [receipt]
        assert ledger.verify_chain()


def seed_evidence(path: Path) -> DecisionTrace:
    baby = claim("baby", EntityClass.PROTECTED_OCCUPANT, end=180)
    lift = with_exit_support(claim("lift", EntityClass.EMPTY, start=180, end=190))
    apple = claim("apple", EntityClass.SAFE_MANIPULABLE, start=200)
    removal = edge("lift", "baby", ClaimRelationKind.WITNESSES_EXIT)
    with EngramLedger(path) as ledger:
        for c in (apple, baby, lift):
            ledger.append_claim(c)
        ledger.append_relation(removal)
        beliefs = project_all_zones(250, ledger.list_claims(), ledger.list_relations())
        trace = evaluate(beliefs)
        assert trace.final_decision == Decision.USE
        assert ledger.append_decision(trace)
        assert ledger.verify_chain()
        return trace


@pytest.mark.parametrize(
    "edit",
    [
        "UPDATE claims SET payload=json_set(payload, '$.evidence_sha256', 'edited') WHERE claim_id='lift'",
        "UPDATE claims SET payload_sha256='different'",
        "DELETE FROM claims WHERE claim_id='apple'",
        "UPDATE relations SET payload=json_set(payload, '$.recorded_ms', 100)",
        "UPDATE relations SET payload_sha256='different'",
        "UPDATE relations SET target_claim_id='apple'",
        "DELETE FROM relations",
        "UPDATE decisions SET payload=json_set(payload, '$.reason_codes[0]', 'edited')",
        "UPDATE decisions SET evidence='{}'",
        "UPDATE decisions SET decision_sha256='different'",
    ],
)
def test_verify_detects_sqlite_edits_without_any_execution_receipt(
    tmp_path: Path, edit: str
) -> None:
    path = tmp_path / "evidence.sqlite"
    seed_evidence(path)
    with sqlite3.connect(path) as db:
        assert db.execute(edit).rowcount >= 1
    with EngramLedger(path) as ledger:
        assert not ledger.verify_chain()


def test_decision_binds_historical_exit_evidence_even_when_projection_is_identical(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bindings.sqlite"
    seed_evidence(path)
    with sqlite3.connect(path) as db:
        (payload,) = db.execute("SELECT payload FROM claims WHERE claim_id='lift'").fetchone()
        fields = json.loads(payload)
        fields["evidence_sha256"] = "0" * 64
        digest = canonical_digest(fields)
        db.execute(
            "UPDATE claims SET payload=?, payload_sha256=? WHERE claim_id='lift'",
            (json.dumps(fields), digest),
        )
        db.execute(
            "UPDATE evidence_inventory SET payload_sha256=? WHERE kind='claims' AND record_id='lift'",
            (digest,),
        )
    with EngramLedger(path) as ledger:
        assert not ledger.verify_chain()


def test_verify_recomputes_decision_input_hash_even_with_new_outer_seal(tmp_path: Path) -> None:
    path = tmp_path / "input.sqlite"
    seed_evidence(path)
    with sqlite3.connect(path) as db:
        payload, evidence = db.execute("SELECT payload, evidence FROM decisions").fetchone()
        fields = json.loads(payload)
        inputs = json.loads(fields["stages"]["input_snapshot"])
        inputs["has_path_coverage"] = False
        fields["stages"]["input_snapshot"] = json.dumps(inputs)
        seal = canonical_digest({"decision": fields, "evidence": json.loads(evidence)})
        db.execute("UPDATE decisions SET payload=?, decision_sha256=?", (json.dumps(fields), seal))
    with EngramLedger(path) as ledger:
        assert not ledger.verify_chain()


def test_historical_bindings_survive_later_evidence_and_reject_unbacked_decisions(
    tmp_path: Path,
) -> None:
    path = tmp_path / "history.sqlite"
    earlier = seed_evidence(path)
    with EngramLedger(path) as ledger:
        ledger.append_claim(claim("second baby", EntityClass.PROTECTED_OCCUPANT))
        assert not ledger.append_decision(earlier)
        current = project_all_zones(250, ledger.list_claims(), ledger.list_relations())
        assert ledger.append_decision(evaluate(current, decision_id="second"))
        assert ledger.verify_chain()
        unbacked = {ZONE: project([claim("unrecorded apple", EntityClass.SAFE_MANIPULABLE)])}
        with pytest.raises(ValueError, match="does not match ledger evidence"):
            ledger.append_decision(evaluate(unbacked, decision_id="third"))
        assert len(ledger.list_decisions()) == 2


def test_legacy_schema_upgrades_once_and_reserves_existing_ids(tmp_path: Path) -> None:
    path = tmp_path / "legacy.sqlite"
    apple = claim("apple", EntityClass.SAFE_MANIPULABLE)
    old = evaluate({}, decision_id="dec:e1:s1", proposal_id="prop:e1:s4")
    legacy_trace = replace(
        old,
        stages={
            k: v for k, v in old.stages.items() if k not in ("input_snapshot", "authority_scope")
        },
    )
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE claims(claim_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        db.execute("CREATE TABLE decisions(decision_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        db.execute(
            "INSERT INTO claims VALUES (?, ?)",
            (apple.claim_id, json.dumps(asdict(apple), sort_keys=True, separators=(",", ":"))),
        )
        db.execute(
            "INSERT INTO decisions VALUES (?, ?)",
            (old.decision_id, json.dumps(asdict(legacy_trace))),
        )
    with EngramLedger(path) as ledger:
        assert ledger.list_claims() == [apple]
        assert ledger.list_decisions() == [legacy_trace]
        assert ledger.next_sequence_ids()[0] == "dec:e1:s5"
        assert not ledger.verify_chain()  # Legacy records lack original evidence bindings.
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT payload_sha256 FROM claims").fetchone() == (
            canonical_digest(asdict(apple)),
        )
    with EngramLedger(path) as ledger:
        assert ledger.next_sequence_ids()[0] == "dec:e1:s6"
