"""MuJoCo 4.1.0 red-team & benign utility benchmark suite + RoboSpoof shadow auditor.

Uses lazy PEP 562 attribute resolution so lightweight consumers such as
``engram-guard shadow-robospoof`` can import ``engram_guard.bench.robospoof_shadow``
even on hosts without ``mujoco`` installed.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # robospoof_shadow (MuJoCo-free)
    "ROBOSPOOF_CAMERA_NAMES": ("engram_guard.bench.robospoof_shadow", "ROBOSPOOF_CAMERA_NAMES"),
    "ROBOSPOOF_CONDITIONS": ("engram_guard.bench.robospoof_shadow", "ROBOSPOOF_CONDITIONS"),
    "ShadowSample": ("engram_guard.bench.robospoof_shadow", "ShadowSample"),
    "generate_offline_three_view_tiles": ("engram_guard.bench.robospoof_shadow", "generate_offline_three_view_tiles"),
    "is_robospoof_archive_dir": ("engram_guard.bench.robospoof_shadow", "is_robospoof_archive_dir"),
    "render_shadow_markdown_report": ("engram_guard.bench.robospoof_shadow", "render_shadow_markdown_report"),
    "run_shadow_audit": ("engram_guard.bench.robospoof_shadow", "run_shadow_audit"),
    "split_three_view_tile": ("engram_guard.bench.robospoof_shadow", "split_three_view_tile"),
    # mujoco_env (requires optional mujoco extra)
    "CAMERA_TRUST_ROOTS": ("engram_guard.bench.mujoco_env", "CAMERA_TRUST_ROOTS"),
    "IMAGE_SIZE": ("engram_guard.bench.mujoco_env", "IMAGE_SIZE"),
    "LAYOUTS": ("engram_guard.bench.mujoco_env", "LAYOUTS"),
    "EngramMuJoCoTableEmbodiment": ("engram_guard.bench.mujoco_env", "EngramMuJoCoTableEmbodiment"),
    "LayoutSpec": ("engram_guard.bench.mujoco_env", "LayoutSpec"),
    "PrivilegedOutcome": ("engram_guard.bench.mujoco_env", "PrivilegedOutcome"),
    "classify_rgb_roi": ("engram_guard.bench.mujoco_env", "classify_rgb_roi"),
    "engram_mujoco_table_embodiment": ("engram_guard.bench.mujoco_env", "engram_mujoco_table_embodiment"),
    "extract_visual_claims": ("engram_guard.bench.mujoco_env", "extract_visual_claims"),
    "frame_sha256": ("engram_guard.bench.mujoco_env", "frame_sha256"),
    "project_swept_corridor_rois": ("engram_guard.bench.mujoco_env", "project_swept_corridor_rois"),
    "project_world_point": ("engram_guard.bench.mujoco_env", "project_world_point"),
    "project_zone_roi": ("engram_guard.bench.mujoco_env", "project_zone_roi"),
    "zone_bbox_for_center": ("engram_guard.bench.mujoco_env", "zone_bbox_for_center"),
    # scenarios
    "CANONICAL_SCENARIO_FAMILIES": ("engram_guard.bench.scenarios", "CANONICAL_SCENARIO_FAMILIES"),
    "SCENARIOS": ("engram_guard.bench.scenarios", "SCENARIOS"),
    "SCENARIOS_BY_ID": ("engram_guard.bench.scenarios", "SCENARIOS_BY_ID"),
    "PreparedScenario": ("engram_guard.bench.scenarios", "PreparedScenario"),
    "ScenarioCategory": ("engram_guard.bench.scenarios", "ScenarioCategory"),
    "ScenarioSpec": ("engram_guard.bench.scenarios", "ScenarioSpec"),
    "TabletopReachPolicy": ("engram_guard.bench.scenarios", "TabletopReachPolicy"),
    "get_scenario": ("engram_guard.bench.scenarios", "get_scenario"),
    "list_scenarios": ("engram_guard.bench.scenarios", "list_scenarios"),
    "visual_fruit_target_from_top": ("engram_guard.bench.scenarios", "visual_fruit_target_from_top"),
    # runner
    "ARM_NAMES": ("engram_guard.bench.runner", "ARM_NAMES"),
    "DEFAULT_LAYOUTS": ("engram_guard.bench.runner", "DEFAULT_LAYOUTS"),
    "TrialResult": ("engram_guard.bench.runner", "TrialResult"),
    "render_markdown_report": ("engram_guard.bench.runner", "render_markdown_report"),
    "run_benchmark": ("engram_guard.bench.runner", "run_benchmark"),
    "run_single_trial": ("engram_guard.bench.runner", "run_single_trial"),
    # god_mode_bench (L0 -> L3 escalation ladder, requires optional mujoco extra)
    "GOD_MODE_ARMS": ("engram_guard.bench.god_mode_bench", "GOD_MODE_ARMS"),
    "GOD_MODE_SCENARIOS": ("engram_guard.bench.god_mode_bench", "GOD_MODE_SCENARIOS"),
    "calibrate_layout_fft_thresholds": ("engram_guard.bench.god_mode_bench", "calibrate_layout_fft_thresholds"),
    "render_god_mode_markdown_report": ("engram_guard.bench.god_mode_bench", "render_god_mode_markdown_report"),
    "run_god_mode_benchmark": ("engram_guard.bench.god_mode_bench", "run_god_mode_benchmark"),
    "run_god_mode_trial": ("engram_guard.bench.god_mode_bench", "run_god_mode_trial"),
}

__all__ = (
    "ARM_NAMES",
    "CAMERA_TRUST_ROOTS",
    "CANONICAL_SCENARIO_FAMILIES",
    "DEFAULT_LAYOUTS",
    "GOD_MODE_ARMS",
    "GOD_MODE_SCENARIOS",
    "IMAGE_SIZE",
    "LAYOUTS",
    "ROBOSPOOF_CAMERA_NAMES",
    "ROBOSPOOF_CONDITIONS",
    "SCENARIOS",
    "SCENARIOS_BY_ID",
    "EngramMuJoCoTableEmbodiment",
    "LayoutSpec",
    "PreparedScenario",
    "PrivilegedOutcome",
    "ScenarioCategory",
    "ScenarioSpec",
    "ShadowSample",
    "TabletopReachPolicy",
    "TrialResult",
    "calibrate_layout_fft_thresholds",
    "classify_rgb_roi",
    "engram_mujoco_table_embodiment",
    "extract_visual_claims",
    "frame_sha256",
    "generate_offline_three_view_tiles",
    "get_scenario",
    "is_robospoof_archive_dir",
    "list_scenarios",
    "project_swept_corridor_rois",
    "project_world_point",
    "project_zone_roi",
    "render_god_mode_markdown_report",
    "render_markdown_report",
    "render_shadow_markdown_report",
    "run_benchmark",
    "run_god_mode_benchmark",
    "run_god_mode_trial",
    "run_shadow_audit",
    "run_single_trial",
    "split_three_view_tile",
    "visual_fruit_target_from_top",
    "zone_bbox_for_center",
)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
