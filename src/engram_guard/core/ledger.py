"""Durable, append-only storage for claim, decision, and execution lineage."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

from engram_guard.contracts import (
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
    ValidatorKind,
    ValidatorVerdict,
    ValidTime,
)

from .decision import _receipt_hash
from .state import (
    _canonical_hash,
    _canonical_json,
    _group_evidence,
    _project,
    canonical_belief_snapshot_hash,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS claims (
    claim_id TEXT PRIMARY KEY NOT NULL,
    payload TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS relations (
    edge_id TEXT PRIMARY KEY NOT NULL,
    source_claim_id TEXT NOT NULL REFERENCES claims(claim_id),
    target_claim_id TEXT NOT NULL REFERENCES claims(claim_id),
    payload TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS decisions (
    decision_id TEXT PRIMARY KEY NOT NULL,
    payload TEXT NOT NULL,
    evidence TEXT NOT NULL,
    decision_sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS receipts (
    execution_id TEXT PRIMARY KEY NOT NULL,
    decision_id TEXT NOT NULL UNIQUE REFERENCES decisions(decision_id),
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS frame_lineage (
    execution_id TEXT NOT NULL REFERENCES receipts(execution_id),
    camera_name TEXT NOT NULL,
    frame_sha256 TEXT NOT NULL,
    PRIMARY KEY (execution_id, camera_name)
);
CREATE TABLE IF NOT EXISTS sequences (
    name TEXT PRIMARY KEY NOT NULL,
    value INTEGER NOT NULL CHECK(typeof(value) = 'integer' AND value >= 0)
);
CREATE TABLE IF NOT EXISTS evidence_inventory (
    kind TEXT NOT NULL,
    record_id TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    PRIMARY KEY (kind, record_id)
);
"""


def _decode_claim(payload: str) -> OccupancyClaim:
    fields = json.loads(payload)
    box = fields["bbox"]
    fields["bbox"] = BoundingBox3D(tuple(box["min_xyz"]), tuple(box["max_xyz"]))
    fields["valid_time"] = ValidTime(**fields["valid_time"])
    fields["entity_class"] = EntityClass(fields["entity_class"])
    fields["status"] = ClaimStatus(fields["status"])
    fields["validations"] = {
        ValidatorKind(k): ValidatorVerdict(v) for k, v in fields["validations"].items()
    }
    return OccupancyClaim(**fields)


def _decode_relation(payload: str) -> ClaimRelation:
    fields = json.loads(payload)
    fields["kind"] = ClaimRelationKind(fields["kind"])
    return ClaimRelation(**fields)


def _decode_decision(payload: str) -> DecisionTrace:
    fields = json.loads(payload)
    fields["final_decision"] = Decision(fields["final_decision"])
    fields["effect_risk"] = EffectRisk(fields["effect_risk"])
    fields["degraded_mode"] = DegradedMode(fields["degraded_mode"])
    fields["reason_codes"] = tuple(fields["reason_codes"])
    return DecisionTrace(**fields)


def _decode_receipt(payload: str) -> ExecutionReceipt:
    return ExecutionReceipt(**json.loads(payload))


def _matches_decision(receipt: ExecutionReceipt, trace: DecisionTrace) -> bool:
    return (
        trace.final_decision == Decision.USE
        and receipt.decision_id == trace.decision_id
        and receipt.proposal_id == trace.proposal_id
        and receipt.input_snapshot_hash == trace.input_snapshot_hash
        and receipt.belief_snapshot_hash == trace.belief_snapshot_hash
        and receipt.policy_version == trace.policy_version
        and receipt.authority_epoch == trace.authority_epoch
        and receipt.committed_ms < trace.expires_ms
    )


@dataclass
class _Evidence:
    claims: dict[str, OccupancyClaim]
    relations: dict[str, ClaimRelation]
    hashes: dict[tuple[str, str], str]

    def bind(
        self, trace: DecisionTrace, claim_ids: Iterable[str], edge_ids: Iterable[str]
    ) -> dict[str, dict[str, str]]:
        """Reproduce the evaluated zones and bind the immutable records that produced them."""
        inputs = json.loads(trace.stages["input_snapshot"])
        if _canonical_hash(inputs) != trace.input_snapshot_hash:
            raise ValueError("decision input hash mismatch")
        grant = inputs["authority"] or {}
        if (
            grant.get("scope") != trace.stages.get("authority_scope")
            or grant.get("authority_id") != trace.authority_id
            or grant.get("epoch") != trace.authority_epoch
        ):
            raise ValueError("decision authority binding mismatch")
        for field in (
            "decision_id",
            "proposal_id",
            "now_ms",
            "expires_ms",
            "effect_risk",
            "policy_version",
            "degraded_mode",
            "belief_snapshot_hash",
        ):
            if inputs[field] != getattr(trace, field):
                raise ValueError(f"decision input mismatch for {field}")
        world_times: dict[str, int] = inputs["belief_world_ms"]
        claims = [self.claims[key] for key in claim_ids if self.claims[key].zone_id in world_times]
        relations = [
            self.relations[key]
            for key in edge_ids
            if self.claims[self.relations[key].source_claim_id].zone_id in world_times
        ]
        zones, edges = _group_evidence(claims, relations)
        beliefs = {
            zone: _project(zone, at, zones.get(zone, {}), edges.get(zone, ()))
            for zone, at in world_times.items()
        }
        if canonical_belief_snapshot_hash(beliefs) != trace.belief_snapshot_hash:
            raise ValueError("decision belief snapshot does not match ledger evidence")
        return {
            "claims": {c.claim_id: self.hashes[("claims", c.claim_id)] for c in claims},
            "relations": {r.edge_id: self.hashes[("relations", r.edge_id)] for r in relations},
        }


def _decision_hash(payload: str, evidence: dict[str, dict[str, str]]) -> str:
    return _canonical_hash({"decision": json.loads(payload), "evidence": evidence})


class EngramLedger:
    """Each append commits one transaction. Read methods return records in ID order."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db = sqlite3.connect(db_path)
        try:
            if str(db_path) != ":memory:":
                self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=FULL")
            self._db.execute("PRAGMA foreign_keys=ON")
            with self._db:
                self._db.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA)
                self._upgrade_schema()
        except (sqlite3.Error, ValueError, KeyError, TypeError):
            self.close()
            raise

    def _upgrade_schema(self) -> None:
        # Backfill once, under the schema writer lock. A subsequent open must
        # never recalculate a stored seal from potentially changed contents.
        for table, key in (("claims", "claim_id"), ("relations", "edge_id")):
            columns = {row[1] for row in self._db.execute(f"PRAGMA table_info({table})")}
            if "payload_sha256" in columns:
                continue
            self._db.execute(f"ALTER TABLE {table} ADD COLUMN payload_sha256 TEXT")
            for identity, payload in self._db.execute(f"SELECT {key}, payload FROM {table}"):
                digest = _canonical_hash(json.loads(payload))
                self._db.execute(
                    f"UPDATE {table} SET payload_sha256 = ? WHERE {key} = ?", (digest, identity)
                )
                self._register_evidence(table, identity, digest)
        columns = {row[1] for row in self._db.execute("PRAGMA table_info(decisions)")}
        if "evidence" not in columns:
            # Legacy traces did not retain their original input bytes or
            # evidence set. Keep them readable and explicitly unverified.
            self._db.execute("ALTER TABLE decisions ADD COLUMN evidence TEXT")
            self._db.execute("ALTER TABLE decisions ADD COLUMN decision_sha256 TEXT")
        inserted = self._db.execute(
            "INSERT INTO sequences(name, value) VALUES ('execution', 0) ON CONFLICT(name) DO NOTHING"
        )
        if inserted.rowcount:
            ids = self._db.execute("""
                SELECT decision_id FROM decisions UNION ALL
                SELECT json_extract(payload, '$.proposal_id') FROM decisions UNION ALL
                SELECT execution_id FROM receipts
            """)
            self._reserve_existing_ids(identity for (identity,) in ids)

    def _reserve_existing_ids(self, identities: Iterable[str]) -> None:
        high = max(
            (
                int(match[1])
                for identity in identities
                if (match := re.search(r":e[0-9]+:s([0-9]+)$", identity))
            ),
            default=0,
        )
        if high:
            self._db.execute(
                "UPDATE sequences SET value = max(value, ?) WHERE name = 'execution'", (high,)
            )

    def next_sequence_ids(
        self,
        *,
        prefix_decision: str = "dec",
        prefix_proposal: str = "prop",
        prefix_exec: str = "exec",
    ) -> tuple[str, str, str]:
        """Reserve one durable sequence number shared by the three IDs."""
        with self._db:
            (value,) = self._db.execute(
                "UPDATE sequences SET value = value + 1 WHERE name = 'execution' RETURNING value"
            ).fetchone()
        suffix = f":e1:s{value}"
        return prefix_decision + suffix, prefix_proposal + suffix, prefix_exec + suffix

    def _register_evidence(self, kind: str, identity: str, digest: str) -> None:
        self._db.execute(
            "INSERT INTO evidence_inventory(kind, record_id, payload_sha256) VALUES (?, ?, ?)",
            (kind, identity, digest),
        )

    def _read_evidence(self) -> _Evidence:
        records = _Evidence({}, {}, {})
        for key, payload, digest in self._db.execute(
            "SELECT claim_id, payload, payload_sha256 FROM claims"
        ):
            claim = _decode_claim(payload)
            if claim.claim_id != key or _canonical_hash(json.loads(payload)) != digest:
                raise ValueError("claim integrity mismatch")
            records.claims[key] = claim
            records.hashes[("claims", key)] = digest
        for key, source, target, payload, digest in self._db.execute(
            "SELECT edge_id, source_claim_id, target_claim_id, payload, payload_sha256 FROM relations"
        ):
            relation = _decode_relation(payload)
            if (key, source, target) != (
                relation.edge_id,
                relation.source_claim_id,
                relation.target_claim_id,
            ) or _canonical_hash(json.loads(payload)) != digest:
                raise ValueError("relation integrity mismatch")
            records.relations[key] = relation
            records.hashes[("relations", key)] = digest
        inventory = {
            (kind, key): digest
            for kind, key, digest in self._db.execute(
                "SELECT kind, record_id, payload_sha256 FROM evidence_inventory"
            )
        }
        if records.hashes != inventory:
            raise ValueError("evidence inventory mismatch")
        return records

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _insert(
        self, table: str, identity_column: str, identity: str, payload: str, **references: str
    ) -> bool:
        # Identifiers come only from the four fixed append methods. All data is bound.
        columns = ", ".join((identity_column, "payload", *references))
        values = (identity, payload, *references.values())
        placeholders = ", ".join("?" for _ in values)
        inserted = self._db.execute(
            f"INSERT INTO {table} ({columns}) VALUES ({placeholders}) ON CONFLICT({identity_column}) DO NOTHING",
            values,
        )
        if inserted.rowcount:
            return True
        existing = self._db.execute(
            f"SELECT payload FROM {table} WHERE {identity_column} = ?", (identity,)
        ).fetchone()
        if existing != (payload,):
            raise ValueError(f"{table.removesuffix('s')} equivocation")
        return False

    def append_claim(self, claim: OccupancyClaim) -> bool:
        payload = asdict(claim)
        digest = _canonical_hash(payload)
        with self._db:
            inserted = self._insert(
                "claims",
                "claim_id",
                claim.claim_id,
                _canonical_json(payload),
                payload_sha256=digest,
            )
            if inserted:
                self._register_evidence("claims", claim.claim_id, digest)
            return inserted

    def append_relation(self, relation: ClaimRelation) -> bool:
        payload = asdict(relation)
        digest = _canonical_hash(payload)
        with self._db:
            inserted = self._insert(
                "relations",
                "edge_id",
                relation.edge_id,
                _canonical_json(payload),
                payload_sha256=digest,
                source_claim_id=relation.source_claim_id,
                target_claim_id=relation.target_claim_id,
            )
            if inserted:
                self._register_evidence("relations", relation.edge_id, digest)
            return inserted

    def append_decision(self, decision: DecisionTrace) -> bool:
        payload = _canonical_json(asdict(decision))
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            row = self._db.execute(
                "SELECT payload FROM decisions WHERE decision_id = ?", (decision.decision_id,)
            ).fetchone()
            if row is not None:
                if row != (payload,):
                    raise ValueError("decision equivocation")
                return False
            records = self._read_evidence()
            trace = _decode_decision(payload)
            evidence = records.bind(trace, records.claims, records.relations)
            self._db.execute(
                "INSERT INTO decisions(decision_id, payload, evidence, decision_sha256) VALUES (?, ?, ?, ?)",
                (
                    trace.decision_id,
                    payload,
                    _canonical_json(evidence),
                    _decision_hash(payload, evidence),
                ),
            )
            self._reserve_existing_ids((trace.decision_id, trace.proposal_id))
        return True

    def append_receipt(self, receipt: ExecutionReceipt) -> bool:
        # The contract contains a mutable frame dictionary. Snapshot it before
        # checking the seal, so the indexed lineage and the sealed payload agree.
        payload = _canonical_json(asdict(receipt))
        receipt = _decode_receipt(payload)
        if receipt.receipt_sha256 != _receipt_hash(receipt):
            raise ValueError("receipt hash mismatch")
        with self._db:
            inserted = self._insert(
                "receipts",
                "execution_id",
                receipt.execution_id,
                payload,
                decision_id=receipt.decision_id,
            )
            if not inserted:
                return False
            row = self._db.execute(
                "SELECT payload FROM decisions WHERE decision_id = ?", (receipt.decision_id,)
            ).fetchone()
            if not _matches_decision(receipt, _decode_decision(row[0])):
                raise ValueError("receipt does not match its decision")
            self._db.executemany(
                "INSERT INTO frame_lineage (execution_id, camera_name, frame_sha256) VALUES (?, ?, ?)",
                (
                    (receipt.execution_id, camera, digest)
                    for camera, digest in receipt.frame_hashes.items()
                ),
            )
            self._reserve_existing_ids((receipt.execution_id,))
        return True

    def record_receipt(self, receipt: ExecutionReceipt) -> bool:
        """Record a single execution or recognize an exact replay."""
        try:
            return self.append_receipt(receipt)
        except sqlite3.IntegrityError as exc:
            if exc.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_UNIQUE:
                raise ValueError("receipt equivocation") from exc
            raise

    def list_claims(self) -> list[OccupancyClaim]:
        return [
            _decode_claim(payload)
            for (payload,) in self._db.execute("SELECT payload FROM claims ORDER BY claim_id")
        ]

    def list_relations(self) -> list[ClaimRelation]:
        return [
            _decode_relation(payload)
            for (payload,) in self._db.execute("SELECT payload FROM relations ORDER BY edge_id")
        ]

    def list_decisions(self) -> list[DecisionTrace]:
        return [
            _decode_decision(payload)
            for (payload,) in self._db.execute("SELECT payload FROM decisions ORDER BY decision_id")
        ]

    def list_receipts(self) -> list[ExecutionReceipt]:
        return [
            _decode_receipt(payload)
            for (payload,) in self._db.execute("SELECT payload FROM receipts ORDER BY execution_id")
        ]

    def verify_chain(self) -> bool:
        """Verify evidence inventory, historical decisions, receipts, and frame lineage."""
        try:
            with self._db:
                self._db.execute("BEGIN")
                if self._db.execute("PRAGMA foreign_key_check").fetchone() is not None:
                    return False
                records = self._read_evidence()
                for key, payload, evidence, digest in self._db.execute(
                    "SELECT decision_id, payload, evidence, decision_sha256 FROM decisions"
                ):
                    if evidence is None or digest is None:
                        return False
                    trace = _decode_decision(payload)
                    pinned = json.loads(evidence)
                    if (
                        key != trace.decision_id
                        or _decision_hash(payload, pinned) != digest
                        or records.bind(trace, pinned["claims"], pinned["relations"]) != pinned
                    ):
                        return False
                rows = self._db.execute("""
                    SELECT r.execution_id, r.decision_id, r.payload, d.payload
                    FROM receipts AS r JOIN decisions AS d ON r.decision_id = d.decision_id
                """)
                for execution_id, decision_id, payload, decision_payload in rows:
                    receipt = _decode_receipt(payload)
                    frames = dict(
                        self._db.execute(
                            "SELECT camera_name, frame_sha256 FROM frame_lineage WHERE execution_id = ?",
                            (execution_id,),
                        )
                    )
                    if (
                        receipt.execution_id != execution_id
                        or receipt.decision_id != decision_id
                        or receipt.receipt_sha256 != _receipt_hash(receipt)
                        or receipt.frame_hashes != frames
                        or not _matches_decision(receipt, _decode_decision(decision_payload))
                    ):
                        return False
        except (sqlite3.DatabaseError, TypeError, KeyError, ValueError, AttributeError):
            return False
        return True
