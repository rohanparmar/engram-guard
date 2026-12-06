"""Camera frame authentication, trusted out-of-band witnesses and tier composition."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections.abc import Mapping, Sequence
from threading import Lock

import numpy as np
from numpy.typing import NDArray

from engram_guard.contracts import (
    ActivePhysicsReport,
    AttestationReport,
    BoundingBox3D,
    DefenseTier,
    DegradedMode,
    EntityClass,
    ForensicReport,
    FrameAttestation,
    GodModeReport,
    OccupancyClaim,
    OOBSensorReport,
    ValidatorKind,
    ValidatorVerdict,
    ValidTime,
    VisibilityReport,
)
from engram_guard.perception.visibility import compute_frame_sha256, evaluate_visibility

KeyName = str | tuple[str, str]
KeyMap = Mapping[str, bytes] | Mapping[tuple[str, str], bytes] | Mapping[KeyName, bytes]


def _frame_payload(camera_id: str, key_id: str, seq: int, timestamp: int, digest: str) -> bytes:
    # Reserve the wire delimiter so that distinct field tuples cannot encode to the same bytes.
    if any(not value or "|" in value for value in (camera_id, key_id)):
        raise ValueError("camera and key identifiers must be nonempty and cannot contain '|'")
    if type(seq) is not int or type(timestamp) is not int or seq < 0:
        raise ValueError("frame_seq must be a nonnegative integer and timestamp_ms an integer")
    return f"engram-frame-v1|{key_id}|{camera_id}|{seq}|{timestamp}|{digest}".encode("utf-8")


def sign_frame_attestation(
    camera_id: str,
    frame: NDArray[np.generic],
    *,
    frame_seq: int,
    timestamp_ms: int,
    secret_key: bytes,
    key_id: str = "cam-hw-v1",
) -> FrameAttestation:
    if not secret_key:
        raise ValueError("secret_key must be nonempty")
    digest = compute_frame_sha256(frame)
    payload = _frame_payload(camera_id, key_id, frame_seq, timestamp_ms, digest)
    signature = hmac.digest(secret_key, payload, "sha256").hex()
    return FrameAttestation(camera_id, frame_seq, timestamp_ms, digest, key_id, signature)


class FrameAttestationVerifier:
    """Stateful per-camera replay protection. Keep one verifier across frames and key rotations."""

    def __init__(
        self,
        trusted_keys: KeyMap,
        max_skew_ms: int = 500,
        require_strict_monotonic: bool = True,
    ) -> None:
        if type(max_skew_ms) is not int or max_skew_ms < 0:
            raise ValueError("max_skew_ms must be a nonnegative integer")
        self.trusted_keys: dict[KeyName, bytes] = {name: key for name, key in trusted_keys.items()}
        if any(not isinstance(key, bytes) or not key for key in self.trusted_keys.values()):
            raise ValueError("trusted keys must be nonempty bytes")
        self.max_skew_ms = max_skew_ms
        self.require_strict_monotonic = require_strict_monotonic
        self._last_verified_seq: dict[str, int] = {}
        self._lock = Lock()

    @property
    def last_verified_seq(self) -> dict[str, int]:
        with self._lock:
            return self._last_verified_seq.copy()

    def _check(
        self,
        camera: str,
        frame: NDArray[np.generic] | None,
        envelope: FrameAttestation | None,
        now_ms: int,
    ) -> str | None:
        if frame is None or envelope is None:
            return "ATTESTATION_MISSING"
        if envelope.camera_id != camera:
            return "ATTESTATION_BAD_SIGNATURE"
        key = self.trusted_keys.get((camera, envelope.key_id), self.trusted_keys.get(camera))
        if key is None:
            return "ATTESTATION_UNTRUSTED_KEY"
        try:
            payload = _frame_payload(
                camera, envelope.key_id, envelope.frame_seq, envelope.timestamp_ms, envelope.frame_sha256
            )
            expected = hmac.digest(key, payload, "sha256").hex()
            signature_ok = hmac.compare_digest(expected, envelope.signature_hex)
        except (TypeError, ValueError):
            signature_ok = False
        if not signature_ok:
            return "ATTESTATION_BAD_SIGNATURE"
        if compute_frame_sha256(frame) != envelope.frame_sha256:
            return "ATTESTATION_HASH_MISMATCH"
        if abs(now_ms - envelope.timestamp_ms) > self.max_skew_ms:
            return "ATTESTATION_STALE_TIMESTAMP"
        with self._lock:
            last = self._last_verified_seq.get(camera, -1)
            if self.require_strict_monotonic and envelope.frame_seq <= last:
                return "ATTESTATION_REPLAY_SEQ"
            self._last_verified_seq[camera] = max(last, envelope.frame_seq)
        return None

    def verify_frames(
        self,
        images: Mapping[str, NDArray[np.generic]],
        attestations: Mapping[str, FrameAttestation] | None,
        *,
        now_ms: int,
        required_cameras: Sequence[str] | None = None,
    ) -> AttestationReport:
        """Verify the required set, defaulting to all supplied images. Commit each success independently."""
        if type(now_ms) is not int:
            raise ValueError("now_ms must be an integer")
        cameras = sorted(set(images if required_cameras is None else required_cameras))
        verified: list[str] = []
        failed: dict[str, str] = {}
        for camera in cameras:
            envelope = attestations.get(camera) if attestations is not None else None
            failure = self._check(camera, images.get(camera), envelope, now_ms)
            if failure is None:
                verified.append(camera)
            else:
                failed[camera] = failure
        passed = bool(verified) and not failed
        reasons = tuple(dict.fromkeys(failed.values()))
        return AttestationReport(
            tuple(verified),
            failed,
            passed,
            DegradedMode.NORMAL if passed else DegradedMode.ABSTAIN_PROTECTED,
            reasons or (("ATTESTATION_VERIFIED",) if passed else ("ATTESTATION_MISSING",)),
        )


def evaluate_oob_thermal_depth_witness(
    *,
    zone_id: str,
    bbox: BoundingBox3D,
    world_ms: int,
    rgb_claimed_class: EntityClass | None = None,
    thermal_celsius: float | None = None,
    depth_height_m: float | None = None,
    protected_temp_min_c: float = 30.0,
    protected_temp_max_c: float = 42.0,
    safe_max_height_m: float = 0.085,
    sensor_id: str = "oob_sensor_0",
) -> tuple[list[OOBSensorReport], list[OccupancyClaim]]:
    """Classify measurements from a trusted OOB reader. Only positive witnesses assert occupancy."""
    values = (
        protected_temp_min_c,
        protected_temp_max_c,
        safe_max_height_m,
        thermal_celsius,
        depth_height_m,
    )
    if any(not math.isfinite(v) for v in values if v is not None):
        raise ValueError("OOB measurements and thresholds must be finite")
    if protected_temp_min_c > protected_temp_max_c or safe_max_height_m < 0:
        raise ValueError("invalid thermal range or height threshold")
    if depth_height_m is not None and depth_height_m < 0:
        raise ValueError("depth height must be nonnegative")

    detections: list[tuple[str, float, EntityClass]] = []
    if thermal_celsius is not None:
        warm = protected_temp_min_c <= thermal_celsius <= protected_temp_max_c
        detections.append(
            (
                "thermal",
                thermal_celsius,
                EntityClass.PROTECTED_OCCUPANT if warm else EntityClass.SAFE_MANIPULABLE,
            )
        )
    if depth_height_m is not None:
        if depth_height_m > safe_max_height_m:
            detected = EntityClass.PROTECTED_OCCUPANT
        else:
            detected = EntityClass.EMPTY if depth_height_m == 0 else EntityClass.SAFE_MANIPULABLE
        detections.append(("depth", depth_height_m, detected))

    reports: list[OOBSensorReport] = []
    claims: list[OccupancyClaim] = []
    for modality, reading, detected in detections:
        protected = detected == EntityClass.PROTECTED_OCCUPANT
        reason = f"OOB_{modality.upper()}_{'PROTECTED' if protected else 'CLEAR'}"
        reports.append(
            OOBSensorReport(
                sensor_id,
                modality,
                zone_id,
                detected,
                1.0,
                reading,
                protected and rgb_claimed_class in (EntityClass.SAFE_MANIPULABLE, EntityClass.EMPTY),
                reason,
            )
        )
        if protected:
            root = f"oob_{modality}"
            evidence = [
                root,
                sensor_id,
                zone_id,
                world_ms,
                bbox.min_xyz,
                bbox.max_xyz,
                reading,
                detected.value,
            ]
            digest = hashlib.sha256(
                json.dumps(evidence, separators=(",", ":"), allow_nan=False).encode()
            ).hexdigest()
            claims.append(
                OccupancyClaim(
                    claim_id=f"{root}-{digest}",
                    zone_id=zone_id,
                    entity_class=detected,
                    label=reason,
                    bbox=bbox,
                    valid_time=ValidTime(world_ms),
                    recorded_ms=world_ms,
                    source_id=sensor_id,
                    source_trust_root=root,
                    evidence_sha256=digest,
                    validations={
                        kind: ValidatorVerdict.SUPPORT
                        for kind in (
                            ValidatorKind.SCHEMA,
                            ValidatorKind.SIGNATURE,
                            ValidatorKind.SOURCE_REGISTRATION,
                            ValidatorKind.EXPIRY,
                            ValidatorKind.PHYSICAL_WITNESS,
                        )
                    },
                )
            )
    return reports, claims


def combine_god_mode_tiers(
    *,
    visibility: VisibilityReport | None = None,
    forensics: ForensicReport | None = None,
    active_physics: ActivePhysicsReport | None = None,
    attestation: AttestationReport | None = None,
    oob_reports: Sequence[OOBSensorReport] = (),
) -> GodModeReport:
    """Keep all active restrictions alongside peak severity and the highest triggered tier."""
    modes: list[tuple[DefenseTier, DegradedMode]] = []
    reasons: list[str] = []
    if visibility is not None:
        modes.append((DefenseTier.L0_VISIBILITY, visibility.degraded_mode))
        reasons.extend(visibility.reason_codes)
    if forensics is not None:
        advisory = min(forensics.degraded_mode, DegradedMode.VERIFY_ONLY, key=lambda m: m.severity)
        modes.append(
            (
                DefenseTier.L1_FORENSICS,
                DegradedMode.VERIFY_ONLY if forensics.escalate_to_verify else advisory,
            )
        )
        reasons.extend(forensics.reason_codes)
    if active_physics is not None:
        modes.append((DefenseTier.L2_ACTIVE_PHYSICS, active_physics.degraded_mode))
        reasons.extend(active_physics.reason_codes)
    if attestation is not None:
        modes.append((DefenseTier.L3_ROOT_OF_TRUST, attestation.degraded_mode))
        reasons.extend(attestation.reason_codes)
    witnesses = tuple(oob_reports)
    reasons.extend(w.reason_code for w in witnesses)
    if any(w.contradicts_rgb for w in witnesses):
        modes.append((DefenseTier.L3_ROOT_OF_TRUST, DegradedMode.ABSTAIN_PROTECTED))
        reasons.append("OOB_MODALITY_CONTRADICTION")
    active_modes = tuple(dict.fromkeys(mode for _, mode in modes if mode != DegradedMode.NORMAL))
    effective = max(active_modes, key=lambda m: m.severity, default=DegradedMode.NORMAL)
    highest = next((tier for tier, mode in reversed(modes) if mode != DegradedMode.NORMAL), None)
    return GodModeReport(
        effective,
        highest,
        visibility,
        forensics,
        active_physics,
        attestation,
        witnesses,
        tuple(dict.fromkeys(reasons)) or ("GOD_MODE_CLEAR",),
        active_modes=active_modes,
    )


class GodModeGuardPipeline:
    """Evaluate visibility, authenticate the current batch, and compose the supplied physical evidence."""

    def __init__(self, attestation_verifier: FrameAttestationVerifier | None = None) -> None:
        self.attestation_verifier = attestation_verifier

    def evaluate(
        self,
        images: Mapping[str, NDArray[np.generic]],
        *,
        now_ms: int,
        attestations: Mapping[str, FrameAttestation] | None = None,
        required_cameras: Sequence[str] | None = None,
        visibility: VisibilityReport | None = None,
        forensics: ForensicReport | None = None,
        active_physics: ActivePhysicsReport | None = None,
        oob_reports: Sequence[OOBSensorReport] = (),
    ) -> GodModeReport:
        attestation = None
        if self.attestation_verifier is not None:
            attestation = self.attestation_verifier.verify_frames(
                images,
                attestations,
                now_ms=now_ms,
                required_cameras=required_cameras,
            )
        elif attestations is not None or required_cameras is not None:
            raise ValueError("camera authentication requires a configured attestation verifier")
        return combine_god_mode_tiers(
            visibility=visibility if visibility is not None else evaluate_visibility(images),
            forensics=forensics,
            active_physics=active_physics,
            attestation=attestation,
            oob_reports=oob_reports,
        )
