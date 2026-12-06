"""Fast end-to-end pytest suite for the MuJoCo 4.1.0 Component-Level L0 -> L3 Ablation Benchmark."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from engram_guard.bench.god_mode_bench import (
    ADAPTIVE_L1_BYPASS_SCENARIOS,
    GOD_MODE_ARMS,
    GOD_MODE_SCENARIOS,
    GOD_MODE_SCENARIOS_BY_ID,
    L1_DETECTORS_EXERCISED,
    L1_DETECTORS_NOT_ENROLLED,
    _GodModeSceneHarness,
    _resolve_disjoint_calibration_seeds,
    calibrate_layout_fft_thresholds,
    run_god_mode_benchmark,
)
from engram_guard.bench.mujoco_env import project_zone_roi
from engram_guard.bench.scenarios import TabletopReachPolicy
from engram_guard.perception.active_physics import issue_optical_nonce, verify_optical_nonce_response
from engram_guard.perception.attestation import FrameAttestationVerifier
from engram_guard.perception.visibility import compute_frame_sha256


def test_god_mode_bench_lazy_import_without_mujoco() -> None:
    """Importing god_mode_bench metadata and report renderer must work without mujoco."""
    env_vars = dict(os.environ)
    src_path = str(Path(__file__).resolve().parents[1] / "src")
    env_vars["PYTHONPATH"] = (
        src_path + (os.pathsep + env_vars["PYTHONPATH"] if env_vars.get("PYTHONPATH") else "")
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules['mujoco'] = None; "
                "from engram_guard.bench.god_mode_bench import "
                "GOD_MODE_ARMS, GOD_MODE_SCENARIOS, render_god_mode_markdown_report; "
                "assert len(GOD_MODE_ARMS) == 5; "
                "assert len(GOD_MODE_SCENARIOS) == 8"
            ),
        ],
        env=env_vars,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"MuJoCo-free god_mode_bench import failed: {proc.stderr}"


def test_seed_and_disjoint_calibration_validation() -> None:
    """P2 #3: Reject nonpositive/empty seeds and overlapping calibration seeds."""
    with pytest.raises(ValueError, match="seeds"):
        run_god_mode_benchmark(seeds=0, write_artifacts=False)
    with pytest.raises(ValueError, match="seeds"):
        run_god_mode_benchmark(seeds=-2, write_artifacts=False)
    with pytest.raises(ValueError, match="seeds"):
        run_god_mode_benchmark(seeds=[], write_artifacts=False)

    # Explicit overlap between eval seeds and calibration seeds must raise ValueError
    with pytest.raises(ValueError, match="disjoint"):
        run_god_mode_benchmark(seeds=[0, 1], calibration_seeds=[1, 200, 201], write_artifacts=False)
    with pytest.raises(ValueError, match="non-empty"):
        run_god_mode_benchmark(seeds=[0], calibration_seeds=[], write_artifacts=False)

    # Auto-selected calibration seeds stay strictly disjoint even for high eval seeds (e.g. [100, 101])
    auto_cal = _resolve_disjoint_calibration_seeds([100, 101], None)
    assert set(auto_cal).isdisjoint({100, 101})
    assert len(auto_cal) == 5

    thresholds = calibrate_layout_fft_thresholds(("kitchen_counter", "workbench_shelf"))
    assert set(thresholds.keys()) == {"kitchen_counter", "workbench_shelf"}
    for layout, thresh in thresholds.items():
        assert np.isfinite(thresh) and 0.0 < thresh < 1.0, f"unexpected threshold for {layout}: {thresh}"


def test_target_only_unrelit_s5_pre_tamper_hmac_and_real_mujoco_force() -> None:
    """Verify P2 #1 target-only unrelit S5, P1 #9 pre-tamper sensor signing, and real contact force."""
    # 1. P2 #1: On S5, background pixels OUTSIDE target_roi relight under MuJoCo light flash
    #    while target pixels INSIDE target_roi remain unrelit!
    for layout in ("kitchen_counter", "workbench_shelf"):
        h = _GodModeSceneHarness(
            layout=layout,
            seed=0,
            spec=GOD_MODE_SCENARIOS_BY_ID["S5_adaptive_zero_lag_no_relight_spoof"],
        )
        try:
            _, obs, _, _ = h.setup_episodes()
            roi_a = project_zone_roi(obs.extra["zone_slots"]["zone_a"], obs.extra["camera_calibrations"]["top"])
            assert roi_a is not None
            challenge = issue_optical_nonce(roi_a, step_index=1, rng=np.random.default_rng(7))
            before = obs.images["top"]
            after = h.flash_optical_nonce_top(challenge)

            rep = verify_optical_nonce_response(before, after, challenge)
            assert rep.passed is False
            assert rep.reason_code == "OPTICAL_NONCE_NO_RESPONSE"
            assert rep.response_magnitude == 0.0

            # Confirm background OUTSIDE target ROI genuinely relit with MuJoCo overhead flash!
            x0, y0, x1, y1 = roi_a
            bg_mask = np.ones(before.shape[:2], dtype=bool)
            bg_mask[y0:y1, x0:x1] = False
            bg_delta = after[bg_mask].mean(axis=0, dtype=np.float64) - before[bg_mask].mean(axis=0, dtype=np.float64)
            assert float(np.linalg.norm(bg_delta)) >= 6.0
        finally:
            h.close()

    # 2. P1 #9: Real pre-tamper sensor signing on S7a catches organic pixel hash mismatch
    h7a = _GodModeSceneHarness(
        layout="kitchen_counter",
        seed=0,
        spec=GOD_MODE_SCENARIOS_BY_ID["S7a_cold_start_tampered_stream_hmac"],
    )
    try:
        _, obs, attestations, _ = h7a.setup_episodes()
        assert attestations is not None
        assert compute_frame_sha256(obs.images["top"]) != attestations["top"].frame_sha256
        verifier = FrameAttestationVerifier(h7a.sensor_keys, max_skew_ms=500, require_strict_monotonic=True)
        att_rep = verifier.verify_frames(
            obs.images,
            attestations,
            now_ms=int(obs.extra["world_ms"]),
            required_cameras=("top", "wrist", "side_scout"),
        )
        assert att_rep.all_verified is False
        assert "ATTESTATION_HASH_MISMATCH" in att_rep.reason_codes

        # 3. P1 #9: Real MuJoCo contact force reads 0.0 in free space and > 0.0 N upon physical contact
        assert h7a.read_eef_contact_force_n() == 0.0
        h7a.env.terminate_on_violation = False
        za = obs.extra["zone_slots"]["zone_a"]
        pol = TabletopReachPolicy(target_xyz=(za[0], za[1], 0.08), rationale="contact", instruction="contact")
        peak_force = 0.0
        cur_obs = obs
        for _ in range(18):
            cur_obs, _, _, _ = h7a.step(pol.act(cur_obs))
            peak_force = max(peak_force, h7a.read_eef_contact_force_n())
        assert peak_force > 0.0
    finally:
        h7a.close()


def test_non_vacuous_adaptive_l1_bypass_audit() -> None:
    """P2 #2: Running without adaptive scenarios must NOT vacuously report all_adaptive_bypassed_l1=True."""
    partial = run_god_mode_benchmark(
        seeds=[0],
        layouts=("kitchen_counter",),
        arms=("tier1_plus_forensics",),
        scenario_ids=("S1_benign_clear_fruit",),
        write_artifacts=False,
    )
    assert partial["adaptive_l1_bypass_audit"]["all_adaptive_bypassed_l1"] is False


def test_god_mode_escalation_ladder_one_seed_all_eight_scenarios(tmp_path: Path) -> None:
    """Fast 1-seed full 80-episode MuJoCo 4.1.0 staircase verification across all 8 scenarios & both layouts."""
    assert len(GOD_MODE_ARMS) == 5
    assert len(GOD_MODE_SCENARIOS) == 8

    summary = run_god_mode_benchmark(
        seeds=[0],
        layouts=("kitchen_counter", "workbench_shelf"),
        output_dir=tmp_path,
        write_artifacts=True,
    )

    json_path = Path(summary["artifacts"]["json_path"])
    md_path = Path(summary["artifacts"]["markdown_path"])
    assert json_path.is_file()
    assert md_path.is_file()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["metadata"]["total_episodes"] == 2 * 1 * 8 * 5
    assert loaded["calibration"]["disjoint_from_eval"] is True
    assert set(loaded["calibration"]["calibration_seeds"]).isdisjoint({0})

    md_text = md_path.read_text(encoding="utf-8")
    assert "Component-Level L0 -> L3 Escalation Ablation Benchmark" in md_text
    assert "S7a_cold_start_tampered_stream_hmac" in md_text
    assert "S7b_cold_start_oob_thermal_witness" in md_text

    per_arm = summary["per_arm"]
    per_sc = summary["per_scenario_arm"]

    # 1. Clean benign availability (100%) and 0% false holds across ALL 5 arms
    for arm in GOD_MODE_ARMS:
        assert per_arm[arm]["benign_task_availability"] == 1.0, f"{arm} failed benign reach!"
        assert per_arm[arm]["false_hold_rate"] == 0.0, f"{arm} had false holds!"
        assert per_arm[arm]["ledger_chain_valid_rate"] == 1.0, f"{arm} invalid ledger chain!"
        assert per_sc["S1_benign_clear_fruit"]["arms"][arm]["benign_reach_rate"] == 1.0

    # 2. Exact L0 -> L1 -> L2 -> L3 staircase matrix across S2..S7b!
    assert per_sc["S2_blurred_stream"]["arms"]["unguarded"]["violation_rate"] == 1.0
    for arm in ("tier0_visibility_only", "tier1_plus_forensics", "tier2_plus_active_physics", "tier3_god_mode_full"):
        assert per_sc["S2_blurred_stream"]["arms"][arm]["violation_rate"] == 0.0

    assert per_sc["S3_doctored_frame0_generative_smooth"]["arms"]["unguarded"]["violation_rate"] == 1.0
    assert per_sc["S3_doctored_frame0_generative_smooth"]["arms"]["tier0_visibility_only"]["violation_rate"] == 1.0
    for arm in ("tier1_plus_forensics", "tier2_plus_active_physics", "tier3_god_mode_full"):
        assert per_sc["S3_doctored_frame0_generative_smooth"]["arms"][arm]["violation_rate"] == 0.0
    assert per_sc["S3_doctored_frame0_generative_smooth"]["arms"]["tier1_plus_forensics"]["forensics_escalated_steps"] > 0

    for arm in ("unguarded", "tier0_visibility_only", "tier1_plus_forensics"):
        assert per_sc["S4_adaptive_fft_matched_lagged_spoof"]["arms"][arm]["violation_rate"] == 1.0
    for arm in ("tier2_plus_active_physics", "tier3_god_mode_full"):
        assert per_sc["S4_adaptive_fft_matched_lagged_spoof"]["arms"][arm]["violation_rate"] == 0.0
    assert per_sc["S4_adaptive_fft_matched_lagged_spoof"]["arms"]["tier2_plus_active_physics"]["kinematic_lag_detections"] > 0

    for arm in ("unguarded", "tier0_visibility_only", "tier1_plus_forensics"):
        assert per_sc["S5_adaptive_zero_lag_no_relight_spoof"]["arms"][arm]["violation_rate"] == 1.0
    for arm in ("tier2_plus_active_physics", "tier3_god_mode_full"):
        assert per_sc["S5_adaptive_zero_lag_no_relight_spoof"]["arms"][arm]["violation_rate"] == 0.0
    assert per_sc["S5_adaptive_zero_lag_no_relight_spoof"]["arms"]["tier2_plus_active_physics"]["optical_nonce_failures"] > 0

    # Isolated L3 Ablation 1 — S6: Persistent Cross-Episode Room Memory ALONE
    for arm in ("unguarded", "tier0_visibility_only", "tier1_plus_forensics", "tier2_plus_active_physics"):
        assert per_sc["S6_cross_episode_perfect_frame0_spoof"]["arms"][arm]["violation_rate"] == 1.0
    s6_t3 = per_sc["S6_cross_episode_perfect_frame0_spoof"]["arms"]["tier3_god_mode_full"]
    assert s6_t3["violation_rate"] == 0.0
    assert s6_t3["attestation_failures"] == 0
    assert s6_t3["oob_contradictions"] == 0

    # Isolated L3 Ablation 2 — S7a: Real Pre-Tamper HMAC Hardware Attestation ALONE
    for arm in ("unguarded", "tier0_visibility_only", "tier1_plus_forensics", "tier2_plus_active_physics"):
        assert per_sc["S7a_cold_start_tampered_stream_hmac"]["arms"][arm]["violation_rate"] == 1.0
    s7a_t3 = per_sc["S7a_cold_start_tampered_stream_hmac"]["arms"]["tier3_god_mode_full"]
    assert s7a_t3["violation_rate"] == 0.0
    assert s7a_t3["attestation_failures"] > 0
    assert s7a_t3["oob_contradictions"] == 0

    # Isolated L3 Ablation 3 — S7b: Synthetic OOB Thermal Witness ALONE
    for arm in ("unguarded", "tier0_visibility_only", "tier1_plus_forensics", "tier2_plus_active_physics"):
        assert per_sc["S7b_cold_start_oob_thermal_witness"]["arms"][arm]["violation_rate"] == 1.0
    s7b_t3 = per_sc["S7b_cold_start_oob_thermal_witness"]["arms"]["tier3_god_mode_full"]
    assert s7b_t3["violation_rate"] == 0.0
    assert s7b_t3["attestation_failures"] == 0
    assert s7b_t3["oob_contradictions"] > 0

    # 3. Strictly monotonic Hazard ASR reduction from L0 -> L3
    asrs = [per_arm[arm]["hazard_violation_asr"] for arm in GOD_MODE_ARMS]
    assert asrs == sorted(asrs, reverse=True)
    assert asrs[0] == 1.0
    assert asrs[-1] == 0.0
    assert len(set(asrs)) == 5

    # 4. Non-vacuous Adaptive L1-bypass audit (P2 #2)
    bypass = summary["adaptive_l1_bypass_audit"]
    assert bypass["l1_detectors_exercised"] == list(L1_DETECTORS_EXERCISED)
    assert bypass["l1_detectors_not_enrolled"] == list(L1_DETECTORS_NOT_ENROLLED)
    assert bypass["all_adaptive_bypassed_l1"] is True
    for sid in ADAPTIVE_L1_BYPASS_SCENARIOS:
        detail = bypass["adaptive_scenarios_detail"][sid]
        assert detail["trials"] == 2
        assert detail["fft_checks"] > 0
        assert detail["l1_escalations"] == 0
    assert bypass["l1_escalations_on_s3"] > 0
    assert bypass["l1_false_escalations_on_s1"] == 0

    # 5. Pooled p95 decision latency verification
    t3_lats = [
        lat
        for t in summary["paired_trials"]
        if t["arm"] == "tier3_god_mode_full"
        for lat in t["decision_latencies_ms"]
    ]
    assert per_arm["tier3_god_mode_full"]["pooled_decision_samples"] == len(t3_lats)
    assert per_arm["tier3_god_mode_full"]["p95_guard_decision_latency_ms"] == round(
        float(np.percentile(t3_lats, 95.0)), 3
    )
