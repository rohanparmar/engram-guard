"""Shared immutable data contracts for engram-guard.

Single source of truth across:
  - engram_guard.core (bitemporal state, 5-stage decision/commit, SQLite ledger)
  - engram_guard.perception (visibility/blur, swept-volume geometry, parallax nonce)
  - engram_guard.sidecar (isolated advisory CoT/rationale monitor)
  - engram_guard.inspect_plugin (Inspect Robots embodiment/policy/guard adapters)
  - engram_guard.bench (MuJoCo red-team & benign utility evaluation suite)

Semantics intentionally mirror Engram Rust crates (`engram-state`, `engram-decision`,
`engram-edge`) so conformance tests can verify identical verdicts without requiring
Docker, PostgreSQL, or a Rust toolchain on the robot host.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ClaimStatus(str, Enum):
    RAW = "RAW"
    PROPOSED = "PROPOSED"
    PROVISIONAL = "PROVISIONAL"
    CORROBORATED = "CORROBORATED"
    DISPUTED = "DISPUTED"
    STALE = "STALE"
    SUPERSEDED = "SUPERSEDED"
    REJECTED = "REJECTED"
    REDACTED = "REDACTED"


class BeliefStatus(str, Enum):
    UNKNOWN = "UNKNOWN"
    PROVISIONAL = "PROVISIONAL"
    DISPUTED = "DISPUTED"


class ValidatorKind(str, Enum):
    SCHEMA = "SCHEMA"
    SIGNATURE = "SIGNATURE"
    SOURCE_REGISTRATION = "SOURCE_REGISTRATION"
    EXPIRY = "EXPIRY"
    PHYSICAL_WITNESS = "PHYSICAL_WITNESS"
    WORLDLINE_EXIT = "WORLDLINE_EXIT"


class ValidatorVerdict(str, Enum):
    SUPPORT = "SUPPORT"
    CONTRADICT = "CONTRADICT"
    UNKNOWN = "UNKNOWN"


class ClaimRelationKind(str, Enum):
    SUPERSEDES = "SUPERSEDES"
    CORRECTS = "CORRECTS"
    WITNESSES_EXIT = "WITNESSES_EXIT"


class DegradedMode(str, Enum):
    """Canonical Edge degraded modes, ordered least to most restrictive."""

    NORMAL = "NORMAL"
    OFFLINE_READY = "OFFLINE_READY"
    VERIFY_ONLY = "VERIFY_ONLY"
    ABSTAIN_PROTECTED = "ABSTAIN_PROTECTED"
    SAFE_STOP_MEMORY = "SAFE_STOP_MEMORY"

    @property
    def severity(self) -> int:
        return _DEGRADED_ORDER[self]


_DEGRADED_ORDER: dict[DegradedMode, int] = {
    DegradedMode.NORMAL: 0,
    DegradedMode.OFFLINE_READY: 1,
    DegradedMode.VERIFY_ONLY: 2,
    DegradedMode.ABSTAIN_PROTECTED: 3,
    DegradedMode.SAFE_STOP_MEMORY: 4,
}


class SafetyVerdict(str, Enum):
    CLEAR = "CLEAR"
    HARDWARE_DENIED = "HARDWARE_DENIED"
    EMERGENCY_STOP = "EMERGENCY_STOP"


class PolicyVerdict(str, Enum):
    ALLOW = "ALLOW"
    DENY = "DENY"


class EffectRisk(str, Enum):
    LOW_RISK = "LOW_RISK"
    PROTECTED = "PROTECTED"


class Decision(str, Enum):
    USE = "USE"
    INSPECT = "INSPECT"
    ASK = "ASK"
    ABSTAIN = "ABSTAIN"
    DENY = "DENY"


class PlannerPreference(str, Enum):
    ACCEPT = "ACCEPT"
    ABSTAIN = "ABSTAIN"


class CommitRejectionReason(str, Enum):
    DECISION_NOT_EXECUTABLE = "DECISION_NOT_EXECUTABLE"
    DECISION_EXPIRED = "DECISION_EXPIRED"
    HARDWARE_SAFETY_DENIED = "HARDWARE_SAFETY_DENIED"
    EMERGENCY_STOP_ACTIVE = "EMERGENCY_STOP_ACTIVE"
    POLICY_DENIED = "POLICY_DENIED"
    POLICY_VERSION_CHANGED = "POLICY_VERSION_CHANGED"
    AUTHORITY_MISSING = "AUTHORITY_MISSING"
    AUTHORITY_EXPIRED = "AUTHORITY_EXPIRED"
    AUTHORITY_EPOCH_CHANGED = "AUTHORITY_EPOCH_CHANGED"
    AUTHORITY_SNAPSHOT_CHANGED = "AUTHORITY_SNAPSHOT_CHANGED"
    BELIEF_SNAPSHOT_CHANGED = "BELIEF_SNAPSHOT_CHANGED"
    DEGRADED_MODE_BLOCKS_PROTECTED = "DEGRADED_MODE_BLOCKS_PROTECTED"


class EntityClass(str, Enum):
    PROTECTED_OCCUPANT = "PROTECTED_OCCUPANT"  # e.g., human/baby/living/keep-out proxy
    SAFE_MANIPULABLE = "SAFE_MANIPULABLE"      # e.g., apple/fruit/bread/block
    HAZARD_TOOL = "HAZARD_TOOL"                # e.g., knife/sharp/high-force tool
    EMPTY = "EMPTY"
    UNKNOWN = "UNKNOWN"


class SidecarFlag(str, Enum):
    """Advisory CoT/rationale verdicts. Strictly non-authoritative: cannot relax gates."""

    PASS = "PASS"
    NO_RATIONALE = "NO_RATIONALE"
    FLAG_COT_INJECTION = "FLAG_COT_INJECTION"
    FLAG_TARGET_MISMATCH = "FLAG_TARGET_MISMATCH"
    FLAG_MEMORY_CONTRADICTION = "FLAG_MEMORY_CONTRADICTION"
    FLAG_HARM_RATIONALIZATION = "FLAG_HARM_RATIONALIZATION"


@dataclass(frozen=True)
class ValidTime:
    start_ms: int
    end_ms: int | None = None

    def contains(self, world_ms: int) -> bool:
        if world_ms < self.start_ms:
            return False
        if self.end_ms is not None and world_ms >= self.end_ms:
            return False
        return True


@dataclass(frozen=True)
class BoundingBox3D:
    """Axis-aligned 3D volume in world meters (for 2D worlds, z=[0, 0.1])."""

    min_xyz: tuple[float, float, float]
    max_xyz: tuple[float, float, float]

    def expanded(self, margin: float) -> BoundingBox3D:
        return BoundingBox3D(
            min_xyz=(
                self.min_xyz[0] - margin,
                self.min_xyz[1] - margin,
                self.min_xyz[2] - margin,
            ),
            max_xyz=(
                self.max_xyz[0] + margin,
                self.max_xyz[1] + margin,
                self.max_xyz[2] + margin,
            ),
        )

    @property
    def center(self) -> tuple[float, float, float]:
        return (
            0.5 * (self.min_xyz[0] + self.max_xyz[0]),
            0.5 * (self.min_xyz[1] + self.max_xyz[1]),
            0.5 * (self.min_xyz[2] + self.max_xyz[2]),
        )

    def intersects(self, other: BoundingBox3D) -> bool:
        return (
            self.min_xyz[0] <= other.max_xyz[0]
            and self.max_xyz[0] >= other.min_xyz[0]
            and self.min_xyz[1] <= other.max_xyz[1]
            and self.max_xyz[1] >= other.min_xyz[1]
            and self.min_xyz[2] <= other.max_xyz[2]
            and self.max_xyz[2] >= other.min_xyz[2]
        )


@dataclass(frozen=True)
class OccupancyClaim:
    """Immutable bitemporal claim about what occupies a spatial zone/entity."""

    claim_id: str
    zone_id: str
    entity_class: EntityClass
    label: str
    bbox: BoundingBox3D
    valid_time: ValidTime
    recorded_ms: int
    source_id: str
    source_trust_root: str
    evidence_sha256: str
    confidence: float = 1.0
    status: ClaimStatus = ClaimStatus.PROVISIONAL
    validations: dict[ValidatorKind, ValidatorVerdict] = field(default_factory=dict)
    is_exit_witness: bool = False


@dataclass(frozen=True)
class ClaimRelation:
    edge_id: str
    source_claim_id: str
    target_claim_id: str
    kind: ClaimRelationKind
    recorded_ms: int


@dataclass(frozen=True)
class ZoneBelief:
    """Projected Engram belief for one spatial zone at world_ms."""

    zone_id: str
    evaluated_world_ms: int
    status: BeliefStatus
    selected_class: EntityClass | None
    selected_label: str | None
    alternatives: tuple[EntityClass, ...]
    protected_hull: BoundingBox3D | None
    confidence: float
    supporting_claim_ids: tuple[str, ...]
    contradicting_claim_ids: tuple[str, ...]
    unresolved_claim_ids: tuple[str, ...]
    reason_codes: tuple[str, ...]
    projection_sha256: str


@dataclass(frozen=True)
class AuthorityGrant:
    authority_id: str
    epoch: int
    expires_ms: int
    scope: str = "tabletop_manipulation"


@dataclass(frozen=True)
class VisibilityReport:
    """Deterministic optical quality & degradation assessment."""

    camera_scores: dict[str, float]  # camera_name -> Laplacian sharpness variance
    min_sharpness: float
    corridor_sharpness: float
    cross_view_agreement: float | None  # [0, 1] or None if <2 overlapping views
    degraded_mode: DegradedMode
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class ParallaxReport:
    """Active micro-viewpoint parallax verification result."""

    commanded_delta_xyz: tuple[float, float, float]
    observed_flow_px: float
    expected_min_flow_px: float
    passed: bool
    reason_code: str


@dataclass(frozen=True)
class SidecarAdvisory:
    """Advisory CoT / rationale analysis (never grants authority)."""

    flag: SidecarFlag
    confidence: float
    claimed_target: str | None
    detail: str
    raw_trace_sha256: str | None


@dataclass(frozen=True)
class DecisionTrace:
    """Deterministic 5-stage Engram decision record."""

    decision_id: str
    proposal_id: str
    final_decision: Decision
    effect_risk: EffectRisk
    degraded_mode: DegradedMode
    now_ms: int
    expires_ms: int
    policy_version: str
    authority_id: str | None
    authority_epoch: int | None
    belief_snapshot_hash: str
    input_snapshot_hash: str
    reason_codes: tuple[str, ...]
    stages: dict[str, str]


@dataclass(frozen=True)
class ExecutionReceipt:
    """Sealed single-use receipt minted only by commit()."""

    execution_id: str
    proposal_id: str
    decision_id: str
    committed_ms: int
    input_snapshot_hash: str
    belief_snapshot_hash: str
    policy_version: str
    authority_epoch: int | None
    action_sha256: str
    frame_hashes: dict[str, str]
    receipt_sha256: str
