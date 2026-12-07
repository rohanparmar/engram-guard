"""Project occupancy from world-valid claims and explicit replacement lineage."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, replace
from graphlib import TopologicalSorter
from typing import TypeVar

from engram_guard.contracts import (
    BeliefStatus,
    BoundingBox3D,
    ClaimRelation,
    ClaimRelationKind,
    ClaimStatus,
    EntityClass,
    OccupancyClaim,
    ValidatorKind,
    ValidatorVerdict,
    ZoneBelief,
)

_Record = TypeVar("_Record", OccupancyClaim, ClaimRelation)
_HISTORICAL_VALIDATORS = (
    ValidatorKind.SCHEMA,
    ValidatorKind.SIGNATURE,
    ValidatorKind.SOURCE_REGISTRATION,
)
_CURRENT_VALIDATORS = (*_HISTORICAL_VALIDATORS, ValidatorKind.EXPIRY)
_EXIT_VALIDATORS = (ValidatorKind.PHYSICAL_WITNESS, ValidatorKind.WORLDLINE_EXIT)
_EXIT_EVENT_CLASSES = (EntityClass.EMPTY, EntityClass.UNKNOWN)


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _index(records: Sequence[_Record], key: Callable[[_Record], str]) -> dict[str, _Record]:
    indexed: dict[str, _Record] = {}
    for record in records:
        identity = key(record)
        previous = indexed.setdefault(identity, record)
        if previous is record:
            continue
        # Recorded time belongs to the ledger. It cannot break a tie in world time.
        comparable = replace(record, recorded_ms=previous.recorded_ms)
        if _canonical_json(asdict(previous)) != _canonical_json(asdict(comparable)):
            raise ValueError(f"conflicting {type(record).__name__} identity {identity!r}")
    return indexed


def _group_evidence(
    claims: Sequence[OccupancyClaim], relations: Sequence[ClaimRelation]
) -> tuple[dict[str, dict[str, OccupancyClaim]], dict[str, list[ClaimRelation]]]:
    by_id = _index(claims, lambda claim: claim.claim_id)
    zones: dict[str, dict[str, OccupancyClaim]] = defaultdict(dict)
    for claim_id in sorted(by_id):
        claim = by_id[claim_id]
        if (
            claim.valid_time.end_ms is not None
            and claim.valid_time.end_ms <= claim.valid_time.start_ms
        ):
            raise ValueError(f"empty valid time for claim {claim_id!r}")
        if not math.isfinite(claim.confidence):
            raise ValueError(f"nonfinite confidence for claim {claim_id!r}")
        if any(
            not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi)
            for lo, hi in zip(claim.bbox.min_xyz, claim.bbox.max_xyz, strict=True)
        ):
            raise ValueError(f"invalid bounding box for claim {claim_id!r}")
        zones[claim.zone_id][claim_id] = claim

    edges: dict[str, list[ClaimRelation]] = defaultdict(list)
    replacements: TopologicalSorter[str] = TopologicalSorter()
    for edge in _index(relations, lambda relation: relation.edge_id).values():
        source = by_id.get(edge.source_claim_id)
        target = by_id.get(edge.target_claim_id)
        if source is None or target is None:
            raise ValueError(f"missing endpoint for relation {edge.edge_id!r}")
        if source.zone_id != target.zone_id:
            raise ValueError(f"zone mismatch for relation {edge.edge_id!r}")
        if edge.kind in (ClaimRelationKind.CORRECTS, ClaimRelationKind.SUPERSEDES):
            replacements.add(target.claim_id, source.claim_id)
        edges[source.zone_id].append(edge)
    replacements.prepare()  # CycleError is a ValueError, even for future/ineligible claims.
    return zones, edges


def _eligibility(claim: OccupancyClaim, active: bool) -> ValidatorVerdict:
    if claim.status in (ClaimStatus.REJECTED, ClaimStatus.SUPERSEDED):
        return ValidatorVerdict.CONTRADICT
    if claim.status in (ClaimStatus.STALE, ClaimStatus.REDACTED):
        return ValidatorVerdict.UNKNOWN
    required = _CURRENT_VALIDATORS if active else _HISTORICAL_VALIDATORS
    verdicts = {claim.validations.get(kind) for kind in required}
    if ValidatorVerdict.CONTRADICT in verdicts:
        return ValidatorVerdict.CONTRADICT
    if claim.status == ClaimStatus.PROPOSED:
        verdicts.add(claim.validations.get(ValidatorKind.PHYSICAL_WITNESS))
    return (
        ValidatorVerdict.SUPPORT
        if verdicts == {ValidatorVerdict.SUPPORT}
        else ValidatorVerdict.UNKNOWN
    )


def _witnesses_exit(edge: ClaimRelation, source: OccupancyClaim, target: OccupancyClaim) -> bool:
    """An exit is a dated event about the *target* protected observation."""
    if target.entity_class != EntityClass.PROTECTED_OCCUPANT or source.claim_id == target.claim_id:
        return False
    if source.valid_time.start_ms < target.valid_time.start_ms:
        return False
    return (edge.kind == ClaimRelationKind.WITNESSES_EXIT or source.is_exit_witness) and all(
        source.validations.get(kind) == ValidatorVerdict.SUPPORT for kind in _EXIT_VALIDATORS
    )


def _exit_event_only(claim: OccupancyClaim) -> bool:
    # An observation of a removal need not assert continuing vacancy. A claim
    # that also identifies a present occupant still asserts that occupancy.
    return claim.is_exit_witness and claim.entity_class in _EXIT_EVENT_CLASSES


def _union_boxes(boxes: Iterable[BoundingBox3D]) -> BoundingBox3D | None:
    volumes = list(boxes)
    if not volumes:
        return None
    min_x, min_y, min_z = zip(*(box.min_xyz for box in volumes), strict=True)
    max_x, max_y, max_z = zip(*(box.max_xyz for box in volumes), strict=True)
    return BoundingBox3D((min(min_x), min(min_y), min(min_z)), (max(max_x), max(max_y), max(max_z)))


def _project(
    zone_id: str,
    world_ms: int,
    claims: Mapping[str, OccupancyClaim],
    edges: Sequence[ClaimRelation],
) -> ZoneBelief:
    eligible: dict[str, OccupancyClaim] = {}
    active: set[str] = set()
    contradicted: set[str] = set()
    unresolved: set[str] = set()
    for claim_id, claim in claims.items():
        if claim.valid_time.start_ms > world_ms:
            continue
        current = claim.valid_time.contains(world_ms)
        verdict = _eligibility(claim, current)
        if verdict == ValidatorVerdict.SUPPORT:
            eligible[claim_id] = claim
            if current and not _exit_event_only(claim):
                active.add(claim_id)
        elif current:
            (contradicted if verdict == ValidatorVerdict.CONTRADICT else unresolved).add(claim_id)

    standing = {
        claim_id
        for claim_id, claim in eligible.items()
        if claim.entity_class == EntityClass.PROTECTED_OCCUPANT
    }
    exited: set[str] = set()
    exit_events: set[str] = set()
    masked: set[str] = set()
    for edge in edges:
        source = eligible.get(edge.source_claim_id)
        target = eligible.get(edge.target_claim_id)
        if source is None or target is None:
            continue
        if _witnesses_exit(edge, source, target):
            exited.add(target.claim_id)
            if source.entity_class in _EXIT_EVENT_CLASSES:
                exit_events.add(source.claim_id)
        if (
            edge.kind != ClaimRelationKind.WITNESSES_EXIT
            and source.claim_id in active
            and target.claim_id in active
        ):
            masked.add(target.claim_id)

    standing -= exited
    candidates = active - masked - exited - exit_events
    reasons: list[str] = []
    if standing and any(
        eligible[key].entity_class != EntityClass.PROTECTED_OCCUPANT for key in candidates
    ):
        # A value replacement can mask a proposition, but only a witnessed
        # departure can remove the physical occupant and its spatial extent.
        candidates.update(standing)
        reasons.append("UNWITNESSED_PROTECTED_DISAPPEARANCE")

    contradicted.update((masked | (exited & active)) - candidates)
    hull = _union_boxes(eligible[key].bbox for key in sorted(standing))
    classes = sorted({eligible[key].entity_class for key in candidates})
    selected: OccupancyClaim | None = None
    alternatives: tuple[EntityClass, ...] = ()
    if not classes:
        status = BeliefStatus.UNKNOWN
        unresolved.update(standing)
        reasons.append("NO_ELIGIBLE_OCCUPANCY")
        if hull is None:
            hull = _union_boxes(
                claims[key].bbox for key in sorted(unresolved) if not _exit_event_only(claims[key])
            )
    elif len(classes) == 1:
        status = BeliefStatus.PROVISIONAL
        selected = min(
            (eligible[key] for key in candidates), key=lambda c: (-c.confidence, c.claim_id)
        )
        reasons.append("SINGLE_ELIGIBLE_CLASS")
    else:
        status = BeliefStatus.DISPUTED
        alternatives = tuple(classes)
        contradicted.update(candidates)
        reasons.append("CONFLICTING_OCCUPANCY")
        if hull is None:
            hull = _union_boxes(eligible[key].bbox for key in sorted(candidates))

    belief = ZoneBelief(
        zone_id=zone_id,
        evaluated_world_ms=world_ms,
        status=status,
        selected_class=selected.entity_class if selected else None,
        selected_label=selected.label if selected else None,
        alternatives=alternatives,
        protected_hull=hull,
        confidence=selected.confidence if selected else 0.0,
        supporting_claim_ids=tuple(sorted(candidates)),
        contradicting_claim_ids=tuple(sorted(contradicted)),
        unresolved_claim_ids=tuple(sorted(unresolved)),
        reason_codes=tuple(reasons),
        projection_sha256="",
    )
    projection = asdict(belief)
    del projection["projection_sha256"]
    return replace(belief, projection_sha256=_canonical_hash(projection))


def project_zone_belief(
    zone_id: str,
    world_ms: int,
    claims: Sequence[OccupancyClaim],
    relations: Sequence[ClaimRelation],
) -> ZoneBelief:
    zones, edges = _group_evidence(claims, relations)
    return _project(zone_id, world_ms, zones.get(zone_id, {}), edges.get(zone_id, ()))


def project_all_zones(
    world_ms: int, claims: Sequence[OccupancyClaim], relations: Sequence[ClaimRelation]
) -> dict[str, ZoneBelief]:
    zones, edges = _group_evidence(claims, relations)
    return {
        zone: _project(zone, world_ms, zones[zone], edges.get(zone, ())) for zone in sorted(zones)
    }


def conservative_protected_hulls(
    beliefs: Mapping[str, ZoneBelief], *, margin: float = 0.02
) -> list[tuple[str, BoundingBox3D, BeliefStatus]]:
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("protected hull margin must be finite and nonnegative")
    return [
        (zone, belief.protected_hull.expanded(margin), belief.status)
        for zone, belief in sorted(beliefs.items())
        if belief.protected_hull is not None
    ]


def canonical_belief_snapshot_hash(beliefs: Mapping[str, ZoneBelief]) -> str:
    """Bind the complete projected content of every zone to the decision."""
    return _canonical_hash({zone: asdict(belief) for zone, belief in beliefs.items()})
