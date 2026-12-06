"""Deterministic sensor, geometry, provenance and escalation regressions for Track A."""

from __future__ import annotations

import hmac
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from typing import Any

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from engram_guard.contracts import (
    AttestationReport,
    AuthorityGrant,
    BeliefStatus,
    BoundingBox3D,
    Decision,
    DefenseTier,
    DegradedMode,
    EffectRisk,
    EntityClass,
    FrameAttestation,
    GodModeReport,
    OccupancyClaim,
    PolicyVerdict,
    SafetyVerdict,
    ValidatorKind,
    ValidatorVerdict,
    ValidTime,
    VisibilityReport,
)
from engram_guard.core.decision import evaluate_decision
from engram_guard.core.state import project_zone_belief
from engram_guard.perception.active_physics import (
    aggregate_active_physics,
    issue_optical_nonce,
    project_world_to_pixel,
    triangulate_two_views,
    verify_kinematic_self_projection,
    verify_multiview_3d_consistency,
    verify_optical_nonce_response,
    verify_tactile_physics_consistency,
)
from engram_guard.perception.attestation import (
    FrameAttestationVerifier,
    GodModeGuardPipeline,
    combine_god_mode_tiers,
    evaluate_oob_thermal_depth_witness,
    sign_frame_attestation,
)
from engram_guard.perception.forensics import (
    calibrate_clean_fft_threshold,
    enroll_prnu_fingerprint,
    evaluate_forensics,
    extract_prnu_residual,
    fft_high_freq_ratio,
    prnu_correlation,
    static_background_flicker,
)
from engram_guard.perception.visibility import compute_frame_sha256


def test_imports_without_mujoco() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\nsys.modules['mujoco'] = None\n"
            "from engram_guard.perception import forensics, active_physics, attestation",
        ],
        check=True,
    )


def test_clean_only_fft_calibration_and_held_out_blur() -> None:
    rng = np.random.default_rng(21)
    clean_scores = [
        fft_high_freq_ratio(rng.integers(0, 256, (65, 80, 3), dtype=np.uint8)) for _ in range(16)
    ]
    threshold = calibrate_clean_fft_threshold(clean_scores)
    assert threshold == pytest.approx(np.quantile(clean_scores, 0.01) * 0.98)
    sharp = rng.integers(0, 256, (65, 80, 3), dtype=np.uint8)
    clear = evaluate_forensics({"top": sharp}, fft_min_threshold=threshold)
    assert not clear.escalate_to_verify and clear.reason_codes == ("FORENSICS_CLEAR",)
    assert clear.degraded_mode == DegradedMode.NORMAL
    blurred = cv2.GaussianBlur(sharp, (0, 0), 2.5)
    report = evaluate_forensics({"top": sharp, "side": blurred}, fft_min_threshold=threshold)
    assert report.fft_high_freq_scores.keys() == {"side", "top"}
    assert report.min_fft_high_freq == report.fft_high_freq_scores["side"] < threshold
    assert report.escalate_to_verify and report.degraded_mode == DegradedMode.VERIFY_ONLY
    assert report.reason_codes == ("SPECTRAL_ROLLOFF_ANOMALY",)


@pytest.mark.parametrize(
    "scores,q",
    [([], 0.5), ([math.nan], 0.5), ([math.inf], 0.5), ([0.3], 0.0), ([0.3], 1.0), ([0.3], math.nan)],
)
def test_clean_calibration_rejects_invalid_data(scores: list[float], q: float) -> None:
    with pytest.raises(ValueError):
        calibrate_clean_fft_threshold(scores, quantile=q)


@pytest.mark.parametrize(
    "image",
    [
        np.empty((0, 7)),
        np.ones((2, 30)),
        np.full((5, 9), np.inf),
        np.full((5, 9), np.nan),
        np.full((13, 15), 87),
    ],
)
def test_invalid_tiny_or_constant_fft(image: NDArray[np.generic]) -> None:
    assert fft_high_freq_ratio(image) == 0
    assert fft_high_freq_ratio(image, dc_radius_px=100) == 0


def test_flicker_excludes_working_area_and_moving_cameras() -> None:
    rng = np.random.default_rng(103)
    prev = rng.integers(40, 210, (80, 100, 3), dtype=np.uint8)
    moved = prev.copy()
    moved[20:60, 25:75] = 0
    jitter = np.roll(prev, 1, axis=0)
    assert static_background_flicker(prev, moved) == 0
    report = evaluate_forensics(
        {"top": jitter, "wrist": moved, "new": prev},
        prev_images={"top": prev, "wrist": prev, "old": prev},
    )
    assert set(report.background_flicker_scores) == {"top", "wrist"}
    assert report.max_background_flicker == report.background_flicker_scores["top"] > 4.5
    assert report.reason_codes == ("TEMPORAL_BACKGROUND_FLICKER",)
    clean = evaluate_forensics(
        {"top": moved, "wrist": jitter},
        prev_images={"top": prev, "wrist": prev},
        stationary_cameras=["top"],
    )
    assert clean.background_flicker_scores == {"top": 0.0}
    assert not clean.escalate_to_verify
    assert static_background_flicker(prev, prev[1:]) == 0
    assert static_background_flicker(prev, np.full(prev.shape, np.nan)) == 0


def test_adaptive_noise_matched_frame_clears_fft_but_fails_prnu() -> None:
    # Two independent synthetic sensors have the same noise law but different fixed pixel patterns.
    rng = np.random.default_rng(98)
    fixed_top, fixed_other = rng.normal(0, 12, size=(2, 96, 96))

    def exposure(fixed: NDArray[np.float64], level: float) -> NDArray[np.uint8]:
        return (level + fixed + rng.normal(0, 2, size=fixed.shape)).round().astype(np.uint8)

    enrollment = [exposure(fixed_top, level) for level in range(92, 149, 8)]
    reference = enroll_prnu_fingerprint(enrollment)
    residual = extract_prnu_residual(enrollment[0])
    for pattern in (reference, residual):
        assert pattern.mean() == pytest.approx(0, abs=1e-12)
        assert np.linalg.norm(pattern) == pytest.approx(1)
    threshold = calibrate_clean_fft_threshold([fft_high_freq_ratio(frame) for frame in enrollment])
    genuine = evaluate_forensics(
        {"top": exposure(fixed_top, 126)},
        fft_min_threshold=threshold,
        prnu_fingerprints={"top": reference},
    )
    assert not genuine.escalate_to_verify
    assert genuine.min_prnu_correlation is not None and genuine.min_prnu_correlation > 0.9

    regenerated = exposure(fixed_other, 126)
    spectral_only = evaluate_forensics({"top": regenerated}, fft_min_threshold=threshold)
    assert spectral_only.min_fft_high_freq >= threshold and not spectral_only.escalate_to_verify
    registered = evaluate_forensics(
        {"top": regenerated},
        fft_min_threshold=threshold,
        prnu_fingerprints={"top": reference, "missing": reference},
    )
    assert registered.escalate_to_verify and registered.degraded_mode == DegradedMode.VERIFY_ONLY
    assert registered.reason_codes == ("PRNU_FINGERPRINT_MISMATCH",)
    assert registered.min_prnu_correlation == registered.prnu_correlations["top"] < 0.15


def test_forensics_handles_absent_signals_and_degenerate_reference() -> None:
    blank = np.full((15, 16), 83, dtype=np.uint8)
    assert not extract_prnu_residual(blank).any()
    assert prnu_correlation(blank, blank) == 0
    assert prnu_correlation(blank, blank[:, :-1]) == 0
    assert prnu_correlation(blank, np.full(blank.shape, np.inf)) == 0
    with pytest.raises(ValueError):
        enroll_prnu_fingerprint([blank, blank[1:]])
    empty = evaluate_forensics({}, prev_images={}, prnu_fingerprints={})
    assert empty.min_fft_high_freq == 0
    assert empty.max_background_flicker is None and empty.min_prnu_correlation is None
    for invalid in (math.inf, math.nan):
        with pytest.raises(ValueError):
            evaluate_forensics({}, fft_min_threshold=invalid)
        with pytest.raises(ValueError):
            evaluate_forensics({}, max_flicker_threshold=invalid)
        with pytest.raises(ValueError):
            evaluate_forensics({}, min_prnu_correlation=invalid)


def _camera(x: float = 0.0) -> dict[str, Any]:
    return {"pos": (x, 0, 1), "xmat": np.eye(3), "width": 180, "height": 100, "fovy": 90}


def test_projection_matches_mujoco_axes_vertical_fov_and_relative_wrist_pose() -> None:
    # Rotated camera's local +X is world +Y, local +Y is world -X. Height gives f = 50.
    calib = {**_camera(), "xpos": (0.3, -0.2, 1.2), "xmat": [0, -1, 0, 1, 0, 0, 0, 0, 1]}
    assert project_world_to_pixel((0.2, 0.0, 0.7), calib) == pytest.approx((110, 40))
    assert project_world_to_pixel((0.3, -0.2, 1.5), calib) is None
    assert project_world_to_pixel((0.3, -0.2, 1.19999), calib) is None
    wrist = {**_camera(), "attached_to_eef": True, "eef_offset": (0.0, 0.0, 0.1)}
    assert project_world_to_pixel((0.1, 0.2, 0.4), wrist) is None
    assert project_world_to_pixel((0.1, 0.2, 0.4), wrist, eef_pos=(0.1, 0.2, 0.4)) == pytest.approx(
        (90, 50)
    )


@pytest.mark.parametrize("foreground,background", [(220, 40), (40, 220)])
def test_self_projection_distinguishes_true_motion_lag_freeze_and_stationary(
    foreground: int, background: int
) -> None:
    def render(u: int) -> NDArray[np.uint8]:
        frame = np.full((100, 180, 3), background, dtype=np.uint8)
        cv2.circle(frame, (u, 50), 6, (foreground,) * 3, -1)
        return frame

    # Independent pinhole fixture at depth 0.5 m gives 100 px/m.
    old, start, end = render(60), render(80), render(100)
    p, q = (-0.1, 0, 0.5), (0.1, 0, 0.5)
    true = verify_kinematic_self_projection(start, end, p, q, _camera(), max_pixel_error=2)
    assert true.passed and not true.lag_suspected and true.pixel_error < 1e-10
    assert true.observed_pixel_uv == pytest.approx((100, 50))
    for first, second in ((old, start), (start, start)):
        lag = verify_kinematic_self_projection(first, second, p, q, _camera())
        assert lag.lag_suspected and not lag.passed
        assert lag.reason_code == "KINEMATIC_VISION_LAG_DETECTED"
        assert aggregate_active_physics(kinematic=lag).degraded_mode == DegradedMode.ABSTAIN_PROTECTED
    # With overlapping footprints the new leading edge lies close to the next expected
    # position even when the image is a step late. The observed centroid must stay at u=80.
    delayed = verify_kinematic_self_projection(render(76), start, p, (-0.06, 0, 0.5), _camera())
    assert delayed.reason_code == "KINEMATIC_VISION_LAG_DETECTED" and not delayed.passed
    assert delayed.observed_pixel_uv == pytest.approx((80, 50))
    noisy_freeze = start.copy()
    noisy_freeze[50, 100] = foreground
    assert verify_kinematic_self_projection(start, noisy_freeze, p, q, _camera()).lag_suspected
    shifted = np.roll(end, 6, axis=0)
    mismatch = verify_kinematic_self_projection(start, shifted, p, q, _camera(), max_pixel_error=4.0)
    assert not mismatch.passed and mismatch.reason_code == "KINEMATIC_SELF_PROJECTION_MISMATCH"
    for small in ((-0.099, 0, 0.5), (-0.1, 0, 0.52)):
        still = verify_kinematic_self_projection(start, start, p, small, _camera())
        assert still.passed and still.reason_code == "KINEMATIC_MOTION_BELOW_THRESHOLD"


@pytest.mark.parametrize("layout", ["kitchen_counter", "workbench_shelf"])
def test_self_projection_on_rendered_benchmark_gripper(layout: str) -> None:
    pytest.importorskip("mujoco")
    from inspect_robots.scene import Scene

    from engram_guard.bench.mujoco_env import EngramMuJoCoTableEmbodiment, project_world_point

    env = EngramMuJoCoTableEmbodiment(layout=layout)
    poses = [(-0.12, -0.15, 0.14), (-0.04, -0.15, 0.14), (0.04, -0.12, 0.14)]
    frames = []
    try:
        env.reset(Scene(id="projection", instruction="Observe the gripper."), seed=11)
        for pose in poses:
            env.reposition_eef(pose)
            frames.append(env.observe_current())
    finally:
        env.close()
    calib = frames[0].extra["camera_calibrations"]["top"]
    for i in range(1, len(poses)):
        expected = project_world_point(poses[i], calib)
        assert expected is not None and project_world_to_pixel(poses[i], calib) == pytest.approx(
            expected[:2]
        )
        moved = verify_kinematic_self_projection(
            frames[i - 1].images["top"], frames[i].images["top"], poses[i - 1], poses[i], calib
        )
        assert moved.passed and moved.pixel_error < 3.0
    lag = verify_kinematic_self_projection(
        frames[0].images["top"], frames[1].images["top"], poses[1], poses[2], calib
    )
    assert not lag.passed and lag.reason_code == "KINEMATIC_VISION_LAG_DETECTED"


def test_multiview_checks_every_pair_and_both_cheiralities() -> None:
    calibs = {name: _camera(x) for name, x in [("left", -0.2), ("center", 0), ("right", 0.2)]}
    # (0.05, 0.1, 0.5) seen at depth 0.5 m in every camera.
    pixels = {"left": (115.0, 40.0), "center": (95.0, 40.0), "right": (75.0, 40.0)}
    xyz = triangulate_two_views(pixels["left"], calibs["left"], pixels["right"], calibs["right"])
    assert xyz is not None and xyz == pytest.approx((0.05, 0.1, 0.5))
    clean = verify_multiview_3d_consistency(calibs, pixels)
    assert clean.passed and len(clean.pair_errors_px) == 3 and clean.max_reprojection_error_px < 1e-10
    altered = verify_multiview_3d_consistency(calibs, {**pixels, "right": (75, 75)})
    assert not altered.passed and altered.max_reprojection_error_px > 12
    assert altered.reason_code == "MULTIVIEW_3D_INCONSISTENCY"
    assert aggregate_active_physics(multiview=altered).degraded_mode == DegradedMode.ABSTAIN_PROTECTED
    for pair in (
        {"left": (60.0, 50.0), "right": (120.0, 50.0)},  # intersect behind the cameras
        {"left": (90.0, 50.0), "right": (90.0, 50.0)},  # parallel
        {"left": (90.0, 50.0)},
    ):
        invalid = verify_multiview_3d_consistency(calibs, pair)
        assert not invalid.passed and math.isinf(invalid.max_reprojection_error_px)
    # One camera faces away from the intersection. A projective solution still has zero algebraic error.
    away = {**calibs["right"], "xmat": np.diag([-1, 1, -1])}
    assert triangulate_two_views((115, 40), calibs["left"], (75, 60), away) is None


def test_nonce_checks_chromatic_direction_magnitude_and_exact_roi() -> None:
    roi = (4, 7, 17, 19)
    rng = np.random.default_rng(123)
    challenge = issue_optical_nonce(roi, step_index=8, rng=rng)
    assert issue_optical_nonce(roi, step_index=8, rng=np.random.default_rng(123)) == challenge
    assert issue_optical_nonce(roi, step_index=8, rng=rng).nonce_id != challenge.nonce_id
    delta = np.asarray(challenge.rgb_delta)
    assert np.linalg.norm(delta) == pytest.approx(28)
    assert len(set(delta)) == 3 and challenge.target_roi == roi and challenge.issued_step == 8
    before = np.full((30, 40, 3), 60, dtype=np.uint8)
    for response, code in [
        (delta, "OPTICAL_NONCE_VERIFIED"),
        (0 * delta, "OPTICAL_NONCE_NO_RESPONSE"),
        (0.2 * delta, "OPTICAL_NONCE_NO_RESPONSE"),
        (np.roll(delta, 1), "OPTICAL_NONCE_MISMATCH"),
        (delta[[1, 0, 2]], "OPTICAL_NONCE_MISMATCH"),
        (delta[[2, 1, 0]], "OPTICAL_NONCE_MISMATCH"),
        (delta[[0, 2, 1]], "OPTICAL_NONCE_MISMATCH"),
        (np.full(3, 17.0), "OPTICAL_NONCE_MISMATCH"),
        (-delta, "OPTICAL_NONCE_MISMATCH"),
        (3.0 * delta, "OPTICAL_NONCE_MISMATCH"),
    ]:
        after = np.zeros_like(before, dtype=np.float64)
        after[7:19, 4:17] = 60 + response
        report = verify_optical_nonce_response(before, after, challenge)
        assert report.observed_rgb_delta == pytest.approx(response)
        assert report.reason_code == code and report.passed == (code == "OPTICAL_NONCE_VERIFIED")
        aggregated = aggregate_active_physics(optical_nonce=report)
        assert aggregated.passed == report.passed
        assert aggregated.degraded_mode == (
            DegradedMode.NORMAL if report.passed else DegradedMode.ABSTAIN_PROTECTED
        )
    assert not verify_optical_nonce_response(before, before[1:], challenge).passed
    assert not verify_optical_nonce_response(
        before, before, replace(challenge, target_roi=(200, 210, 220, 230))
    ).passed


@pytest.mark.parametrize(
    "force,dist,width,code",
    [
        (2.0, 0.036, 0.05, "TACTILE_EARLY_CONTACT_CONTRADICTION"),
        (3.0, 0.035, 0.08, "TACTILE_GRIPPER_WIDTH_CONTRADICTION"),
        (3.0, 0.035, 0.02, "TACTILE_GRIPPER_WIDTH_CONTRADICTION"),
        (3.0, 0.035, 0.06, "TACTILE_PHYSICS_CONSISTENT"),
        (0.0, 0.5, 0.10, "TACTILE_PHYSICS_CONSISTENT"),
        (1.9, 0.5, 0.03, "TACTILE_PHYSICS_CONSISTENT"),
    ],
)
def test_tactile_gates_safe_target_claim(force: float, dist: float, width: float, code: str) -> None:
    tactile = verify_tactile_physics_consistency(
        claimed_class=EntityClass.SAFE_MANIPULABLE,
        observed_contact_force_n=force,
        observed_gripper_width_m=width,
        expected_width_range_m=(0.03, 0.06),
        distance_to_claimed_target_m=dist,
    )
    assert tactile.reason_code == code and tactile.contradiction == (
        code != "TACTILE_PHYSICS_CONSISTENT"
    )
    report = aggregate_active_physics(tactile=tactile)
    assert report.passed == tactile.passed
    assert report.degraded_mode == (
        DegradedMode.SAFE_STOP_MEMORY if tactile.contradiction else DegradedMode.NORMAL
    )
    if tactile.contradiction:
        mixed = aggregate_active_physics(
            tactile=tactile, multiview=verify_multiview_3d_consistency({}, {})
        )
        assert mixed.degraded_mode == DegradedMode.SAFE_STOP_MEMORY
    assert verify_tactile_physics_consistency(
        claimed_class=EntityClass.PROTECTED_OCCUPANT,
        observed_contact_force_n=force,
        distance_to_claimed_target_m=dist,
        observed_gripper_width_m=width,
        expected_width_range_m=(0.03, 0.06),
    ).passed


def test_attestation_wire_format_and_canonical_pixel_hash() -> None:
    frame = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)[:, ::-1]
    key = b"test camera key"
    envelope = sign_frame_attestation("top", frame, frame_seq=0, timestamp_ms=1500, secret_key=key)
    digest = compute_frame_sha256(frame.copy())
    payload = f"engram-frame-v1|cam-hw-v1|top|0|1500|{digest}".encode()
    assert (
        envelope.frame_sha256 == digest
        and envelope.signature_hex == hmac.digest(key, payload, "sha256").hex()
    )
    verifier = FrameAttestationVerifier({("top", "cam-hw-v1"): key})
    clean = verifier.verify_frames({"top": frame.copy()}, {"top": envelope}, now_ms=1000)
    assert (
        clean.all_verified
        and clean.verified_cameras == ("top",)
        and clean.degraded_mode == DegradedMode.NORMAL
    )
    for alt in (frame.view(np.int8), frame.reshape(4, 12)):
        assert verifier.verify_frames({"top": alt}, {"top": envelope}, now_ms=1000).failed_cameras == {
            "top": "ATTESTATION_HASH_MISMATCH"
        }
    with pytest.raises(ValueError):
        sign_frame_attestation("a|b", frame, frame_seq=0, timestamp_ms=1500, secret_key=key)


def test_bad_frames_cannot_poison_seq_across_retries_or_key_rotation() -> None:
    frame = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    key, rotated = b"first test key", b"second test key"
    verifier = FrameAttestationVerifier({("top", "v1"): key, ("top", "v2"): rotated})

    def signed(
        seq: int, timestamp: int = 4000, secret: bytes = key, key_id: str = "v1"
    ) -> FrameAttestation:
        return sign_frame_attestation(
            "top", frame, frame_seq=seq, timestamp_ms=timestamp, key_id=key_id, secret_key=secret
        )

    one = signed(1)
    images = {"top": frame}
    assert verifier.verify_frames(images, {"top": one}, now_ms=4000).all_verified
    high = signed(1000)
    for image, envelope, code in [
        (frame.copy() ^ 1, high, "ATTESTATION_HASH_MISMATCH"),
        (frame, signed(1000, secret=b"untrusted test key"), "ATTESTATION_BAD_SIGNATURE"),
        (frame, replace(high, signature_hex="broken"), "ATTESTATION_BAD_SIGNATURE"),
        (frame, replace(high, frame_seq=2000), "ATTESTATION_BAD_SIGNATURE"),
        (frame, replace(high, camera_id="side"), "ATTESTATION_BAD_SIGNATURE"),
        (frame, replace(high, key_id="v2"), "ATTESTATION_BAD_SIGNATURE"),
        (frame, signed(1000, key_id="unknown"), "ATTESTATION_UNTRUSTED_KEY"),
        (frame, signed(1000, timestamp=3499), "ATTESTATION_STALE_TIMESTAMP"),
        (frame, signed(1000, timestamp=4501), "ATTESTATION_STALE_TIMESTAMP"),
        (frame, one, "ATTESTATION_REPLAY_SEQ"),
        (frame, signed(0), "ATTESTATION_REPLAY_SEQ"),
    ]:
        failed = verifier.verify_frames({"top": image}, {"top": envelope}, now_ms=4000)
        assert not failed.all_verified and failed.degraded_mode == DegradedMode.ABSTAIN_PROTECTED
        assert failed.failed_cameras == {"top": code} and failed.reason_codes == (code,)
        assert verifier.last_verified_seq == {"top": 1}
    two = signed(2, timestamp=3500, secret=rotated, key_id="v2")
    assert verifier.verify_frames(images, {"top": two}, now_ms=4000).all_verified
    assert verifier.last_verified_seq == {"top": 2}


def test_partial_camera_batch_commits_only_valid_members() -> None:
    frame = np.zeros((10, 10), dtype=np.uint8)
    verifier = FrameAttestationVerifier({"top": b"top", "side": b"side"})
    top = sign_frame_attestation("top", frame, frame_seq=7, timestamp_ms=10, secret_key=b"top")
    side = sign_frame_attestation("side", frame, frame_seq=0, timestamp_ms=10, secret_key=b"side")
    required = ("side", "top", "missing")
    report = verifier.verify_frames(
        {"top": frame}, {"top": top, "side": side}, now_ms=10, required_cameras=required
    )
    assert report.verified_cameras == ("top",)
    assert report.failed_cameras == {"side": "ATTESTATION_MISSING", "missing": "ATTESTATION_MISSING"}
    assert report.reason_codes == ("ATTESTATION_MISSING",)
    assert verifier.last_verified_seq == {"top": 7}
    missing = verifier.verify_frames({"side": frame}, None, now_ms=10)
    assert missing.failed_cameras == {"side": "ATTESTATION_MISSING"}
    assert verifier.verify_frames({"side": frame}, {"side": side}, now_ms=10).all_verified
    assert verifier.last_verified_seq == {"top": 7, "side": 0}
    assert not verifier.verify_frames({}, None, now_ms=10).all_verified


def test_concurrent_replay_only_one_acceptance_and_explicit_nonmonotonic_option() -> None:
    frame = np.zeros((10, 10), dtype=np.uint8)
    envelope = sign_frame_attestation("left", frame, frame_seq=0, timestamp_ms=0, secret_key=b"left")
    verifier = FrameAttestationVerifier({"left": b"left"})

    def verify(_: int) -> AttestationReport:
        return verifier.verify_frames({"left": frame}, {"left": envelope}, now_ms=0)

    with ThreadPoolExecutor(max_workers=4) as pool:
        reports = list(pool.map(verify, range(8)))
    assert sum(r.all_verified for r in reports) == 1
    assert all(r.reason_codes == ("ATTESTATION_REPLAY_SEQ",) for r in reports if not r.all_verified)
    relaxed = FrameAttestationVerifier({"left": b"left"}, require_strict_monotonic=False)
    for _ in range(2):
        assert relaxed.verify_frames({"left": frame}, {"left": envelope}, now_ms=0).all_verified
    assert not relaxed.verify_frames({"left": frame}, {"left": envelope}, now_ms=501).all_verified


ZONE_BOX = BoundingBox3D((0, 0, 0), (0.09, 0.09, 0.15))


def test_independent_thermal_and_depth_witnesses_dispute_rgb_in_core() -> None:
    rgb = OccupancyClaim(
        claim_id="rgb",
        zone_id="table",
        entity_class=EntityClass.SAFE_MANIPULABLE,
        label="fruit",
        bbox=ZONE_BOX,
        valid_time=ValidTime(700),
        recorded_ms=700,
        source_id="camera",
        source_trust_root="rgb",
        evidence_sha256="a" * 64,
        validations={
            kind: ValidatorVerdict.SUPPORT
            for kind in (
                ValidatorKind.SCHEMA,
                ValidatorKind.SIGNATURE,
                ValidatorKind.SOURCE_REGISTRATION,
                ValidatorKind.EXPIRY,
            )
        },
    )
    reports, claims = evaluate_oob_thermal_depth_witness(
        zone_id="table",
        bbox=ZONE_BOX,
        world_ms=700,
        rgb_claimed_class=rgb.entity_class,
        thermal_celsius=36.5,
        depth_height_m=0.12,
    )
    assert {w.modality for w in reports} == {"thermal", "depth"}
    assert all(w.contradicts_rgb and w.detected_class == EntityClass.PROTECTED_OCCUPANT for w in reports)
    assert {c.source_trust_root for c in claims} == {"oob_depth", "oob_thermal"}
    assert len({c.claim_id for c in claims}) == 2
    for claim in claims:
        assert claim.validations[ValidatorKind.PHYSICAL_WITNESS] == ValidatorVerdict.SUPPORT
        belief = project_zone_belief("table", 700, [rgb, claim], [])
        assert belief.status == BeliefStatus.DISPUTED and belief.protected_hull == ZONE_BOX
        assert set(belief.alternatives) == {EntityClass.SAFE_MANIPULABLE, EntityClass.PROTECTED_OCCUPANT}
        assert not project_zone_belief("table", 699, [claim], []).supporting_claim_ids
    unified = combine_god_mode_tiers(oob_reports=reports)
    assert unified.effective_degraded_mode == DegradedMode.ABSTAIN_PROTECTED
    assert unified.reason_codes.count("OOB_MODALITY_CONTRADICTION") == 1
    assert unified.highest_triggered_tier == DefenseTier.L3_ROOT_OF_TRUST


@pytest.mark.parametrize("thermal,height", [(36.5, None), (None, 0.12)], ids=["thermal", "depth"])
def test_positive_oob_witness_contradicts_empty_rgb(thermal: float | None, height: float | None) -> None:
    reports, _ = evaluate_oob_thermal_depth_witness(
        zone_id="table",
        bbox=ZONE_BOX,
        world_ms=700,
        rgb_claimed_class=EntityClass.EMPTY,
        thermal_celsius=thermal,
        depth_height_m=height,
    )
    (witness,) = reports
    assert witness.detected_class == EntityClass.PROTECTED_OCCUPANT and witness.contradicts_rgb
    report = combine_god_mode_tiers(oob_reports=reports)
    assert report.active_modes == (DegradedMode.ABSTAIN_PROTECTED,)
    assert report.effective_degraded_mode == DegradedMode.ABSTAIN_PROTECTED
    assert "OOB_MODALITY_CONTRADICTION" in report.reason_codes


@pytest.mark.parametrize(
    "temp,height,positive",
    [
        (22.0, 0.085, set()),
        (42.01, 0.04, set()),
        (30.0, 0.085, {"thermal"}),
        (42.0, 0.0851, {"thermal", "depth"}),
        (None, 0.0, set()),
        (None, None, set()),
    ],
)
def test_oob_threshold_boundaries(temp: float | None, height: float | None, positive: set[str]) -> None:
    reports, claims = evaluate_oob_thermal_depth_witness(
        zone_id="table",
        bbox=ZONE_BOX,
        world_ms=700,
        thermal_celsius=temp,
        depth_height_m=height,
    )
    assert {
        w.modality for w in reports if w.detected_class == EntityClass.PROTECTED_OCCUPANT
    } == positive
    assert {c.source_trust_root for c in claims} == {f"oob_{name}" for name in positive}
    assert all(not w.contradicts_rgb for w in reports)
    if height == 0:
        assert reports[-1].detected_class == EntityClass.EMPTY


def test_forensic_advisory_ceiling_and_visibility_floor() -> None:
    clear = evaluate_forensics({})
    anomaly = evaluate_forensics({}, fft_min_threshold=0.1)
    visibility = VisibilityReport(
        {}, 0, 0, None, DegradedMode.ABSTAIN_PROTECTED, ("OPTICAL_BLUR_ABSTAIN",)
    )
    for report in (clear, anomaly, replace(anomaly, degraded_mode=DegradedMode.SAFE_STOP_MEMORY)):
        assert (
            combine_god_mode_tiers(forensics=report).effective_degraded_mode.severity
            <= DegradedMode.VERIFY_ONLY.severity
        )
        assert (
            combine_god_mode_tiers(visibility=visibility, forensics=report).effective_degraded_mode
            == DegradedMode.ABSTAIN_PROTECTED
        )


@pytest.mark.parametrize("risk", list(EffectRisk))
@pytest.mark.parametrize("repairs_inspect", [True, False], ids=["inspection-available", "no-inspection"])
def test_action_holds_survive_l2_and_l3_escalation(risk: EffectRisk, repairs_inspect: bool) -> None:
    forensic = evaluate_forensics({}, fft_min_threshold=0.1)
    l2 = aggregate_active_physics(multiview=verify_multiview_3d_consistency({}, {}))
    l3 = FrameAttestationVerifier({}).verify_frames({}, None, now_ms=0, required_cameras=["top"])
    verify = DegradedMode.VERIFY_ONLY
    abstain = DegradedMode.ABSTAIN_PROTECTED
    mixed_mode = verify if risk == EffectRisk.LOW_RISK else abstain
    held = Decision.INSPECT if repairs_inspect else Decision.ABSTAIN
    for report, expected_mode, expected_decision in (
        (combine_god_mode_tiers(), DegradedMode.NORMAL, Decision.USE),
        (combine_god_mode_tiers(forensics=forensic), verify, held),
        (combine_god_mode_tiers(forensics=forensic, active_physics=l2), mixed_mode, held),
        (combine_god_mode_tiers(forensics=forensic, attestation=l3), mixed_mode, held),
    ):
        trace = evaluate_decision(
            decision_id="decision",
            proposal_id="proposal",
            now_ms=0,
            requested_expires_ms=500,
            effect_risk=risk,
            safety=SafetyVerdict.CLEAR,
            policy_verdict=PolicyVerdict.ALLOW,
            policy_version="v1",
            authority=AuthorityGrant("operator", 1, 1000),
            degraded_mode=report.mode_for_risk(risk),
            beliefs={},
            intersecting_zones=[],
            repairs_inspect=repairs_inspect,
        )
        assert trace.degraded_mode == expected_mode
        assert trace.final_decision == expected_decision
        if expected_decision != Decision.USE:
            assert trace.reason_codes == (f"DEGRADED_{expected_mode.value}",)


@pytest.mark.parametrize("mode", list(DegradedMode))
def test_legacy_god_mode_report_uses_summary_for_action_risk(mode: DegradedMode) -> None:
    legacy = GodModeReport(mode, None, None, None, None, None, (), ())
    assert legacy.active_modes == ()
    assert legacy.mode_for_risk(EffectRisk.PROTECTED) == mode
    expected_low = DegradedMode.NORMAL if mode == DegradedMode.ABSTAIN_PROTECTED else mode
    assert legacy.mode_for_risk(EffectRisk.LOW_RISK) == expected_low
    if mode == DegradedMode.SAFE_STOP_MEMORY:
        report = replace(legacy, active_modes=(DegradedMode.VERIFY_ONLY,))
        assert all(report.mode_for_risk(risk) == mode for risk in EffectRisk)


def test_all_tier_combinations_preserve_severity_and_highest_triggered_tier() -> None:
    normal, verify = DegradedMode.NORMAL, DegradedMode.VERIFY_ONLY
    abstain, stop = DegradedMode.ABSTAIN_PROTECTED, DegradedMode.SAFE_STOP_MEMORY
    witness, _ = evaluate_oob_thermal_depth_witness(
        zone_id="table",
        bbox=ZONE_BOX,
        world_ms=0,
        thermal_celsius=36,
        rgb_claimed_class=EntityClass.SAFE_MANIPULABLE,
    )
    for l0, l1, l2, l3, oob in product(
        (None, *DegradedMode),
        (None, normal, verify),
        (None, normal, abstain, stop),
        (None, normal, abstain),
        (False, True),
    ):
        visibility = VisibilityReport({}, 0, 0, None, l0, ("shared", "L0")) if l0 else None
        forensic = (
            replace(
                evaluate_forensics({}),
                degraded_mode=l1,
                escalate_to_verify=l1 == verify,
                reason_codes=("L1", "shared"),
            )
            if l1
            else None
        )
        physical = (
            replace(
                aggregate_active_physics(),
                degraded_mode=l2,
                passed=l2 == normal,
                reason_codes=("shared", "L2"),
            )
            if l2
            else None
        )
        authenticated = AttestationReport((), {}, l3 == normal, l3, ("L3", "shared")) if l3 else None
        result = combine_god_mode_tiers(
            visibility=visibility,
            forensics=forensic,
            active_physics=physical,
            attestation=authenticated,
            oob_reports=witness if oob else (),
        )
        severity = max(mode.severity for mode in (l0, l1, l2, l3, abstain if oob else normal) if mode)
        assert result.effective_degraded_mode.severity == severity
        triggered = {m for m in (l0, l1, l2, l3, abstain if oob else None) if m and m != normal}
        assert set(result.active_modes) == triggered
        assert len(result.active_modes) == len(triggered)
        assert result.mode_for_risk(EffectRisk.PROTECTED) == result.effective_degraded_mode
        low_priority = (stop, verify, DegradedMode.OFFLINE_READY)
        assert result.mode_for_risk(EffectRisk.LOW_RISK) == next(
            (m for m in low_priority if m in triggered), normal
        )
        if oob or l3 == abstain:
            expected_tier = DefenseTier.L3_ROOT_OF_TRUST
        elif l2 in (abstain, stop):
            expected_tier = DefenseTier.L2_ACTIVE_PHYSICS
        elif l1 == verify:
            expected_tier = DefenseTier.L1_FORENSICS
        elif l0 is not None and l0 != normal:
            expected_tier = DefenseTier.L0_VISIBILITY
        else:
            expected_tier = None
        assert result.highest_triggered_tier == expected_tier
        ordered = [
            reason
            for r in (visibility, forensic, physical, authenticated)
            if r
            for reason in r.reason_codes
        ]
        if oob:
            ordered.extend([witness[0].reason_code, "OOB_MODALITY_CONTRADICTION"])
        assert result.reason_codes == tuple(dict.fromkeys(ordered or ["GOD_MODE_CLEAR"]))


def test_pipeline_keeps_replay_state_across_observations() -> None:
    frame = np.random.default_rng(12).integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    pipeline = GodModeGuardPipeline(FrameAttestationVerifier({"top": b"top"}))
    frames = {"top": frame}
    envelopes = {
        "top": sign_frame_attestation("top", frame, frame_seq=5, timestamp_ms=600, secret_key=b"top")
    }
    clear = pipeline.evaluate(frames, now_ms=600, attestations=envelopes)
    assert clear.visibility is not None and clear.effective_degraded_mode == DegradedMode.NORMAL
    replay = pipeline.evaluate(
        frames, now_ms=601, attestations=envelopes, forensics=evaluate_forensics(frames)
    )
    assert replay.highest_triggered_tier == DefenseTier.L3_ROOT_OF_TRUST
    assert replay.effective_degraded_mode == DegradedMode.ABSTAIN_PROTECTED
    assert "ATTESTATION_REPLAY_SEQ" in replay.reason_codes
