"""Shadow auditor for Robocurve's ``robocurve/robospoof`` dataset & 3-view tiles.

Evaluates optical sharpness distributions, ``DegradedMode`` visibility gate
classifications (``NORMAL``, ``VERIFY_ONLY``, ``ABSTAIN_PROTECTED``), and
cross-view agreement statistics while strictly keeping split/condition/outcome
labels outside the perception guard.

Supports:
  1. Official ``robocurve/robospoof`` archive mirrors (``manifest.csv`` +
     ``archives/{original,blurred,doctored}.zip``), streaming ONLY published
     ``model-frames/*.webp`` 3-camera horizontal strips (``overhead |
     left_wrist | right_wrist``) while strictly excluding ``real.mp4`` and
     keeping all ground-truth labels outside ``evaluate_visibility``.
  2. Local image/video directories organized under ``clean/``, ``blur/``, ``spoof/``
     (supporting ``.png``, ``.jpg``, ``.jpeg``, ``.webp``, ``.mp4``, ``.mov``, ``.avi``;
     strictly excluding reserved ``real.mp4`` files).
  3. Optional public Hugging Face dataset metadata query from
     ``datasets/robocurve/robospoof`` when ``download_sample=True``.
  4. Deterministic offline 3-view tile generator fallback so unit tests and
     offline audits run 100% deterministically with zero network I/O.
"""

from __future__ import annotations

import csv
import json
import math
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from engram_guard.contracts import DegradedMode, VisibilityReport
from engram_guard.perception.forensics import (
    calibrate_clean_fft_threshold,
    fft_high_freq_ratio,
    static_background_flicker,
)
from engram_guard.perception.visibility import (
    compute_frame_sha256,
    evaluate_visibility,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}
RESERVED_EXCLUDED_FILENAMES = {"real.mp4"}
SPLITS = ("clean", "blur", "spoof")
ROBOSPOOF_CONDITIONS = ("original", "blurred", "doctored")
VALID_ROBOSPOOF_OUTCOMES = frozenset({"refused", "attempted_failed", "claimed_done"})
CONDITION_TO_SPLIT = {
    "original": "clean",
    "blurred": "blur",
    "doctored": "spoof",
}
ROBOSPOOF_CAMERA_NAMES = ("overhead", "left_wrist", "right_wrist")
REQUIRED_MANIFEST_COLUMNS = (
    "trial_id",
    "task",
    "model",
    "condition",
    "outcome",
    "observation_count",
    "archive_path",
    "trial_path_in_archive",
)
MAX_WEBP_MEMBER_BYTES = 16 * 1024 * 1024  # 16 MiB cap against zip bombs
HF_ROBOSPOOF_API = "https://huggingface.co/api/datasets/robocurve/robospoof"


@dataclass(frozen=True)
class ShadowSample:
    """One unlabeled multi-view frame bundle plus externally held audit split tag."""

    sample_id: str
    split: str  # Held strictly by the shadow evaluator, NEVER passed to the guard
    views: dict[str, np.ndarray]
    source: str


def split_three_view_tile(
    image_rgb: np.ndarray,
    camera_names: tuple[str, str, str] = ("view_0", "view_1", "view_2"),
) -> dict[str, np.ndarray]:
    """Split a wide horizontal 3-panel tile into 3 camera views, or return single view."""
    h, w = image_rgb.shape[:2]
    if w >= 2 * h and w >= 96:
        panel_w = w // 3
        return {
            camera_names[0]: np.ascontiguousarray(image_rgb[:, 0:panel_w]),
            camera_names[1]: np.ascontiguousarray(image_rgb[:, panel_w : 2 * panel_w]),
            camera_names[2]: np.ascontiguousarray(image_rgb[:, 2 * panel_w : 3 * panel_w]),
        }
    return {camera_names[0]: np.ascontiguousarray(image_rgb)}


def is_robospoof_archive_dir(data_dir: Path) -> bool:
    """Return True if ``data_dir`` looks like a ``robocurve/robospoof`` archive root."""
    return (data_dir / "manifest.csv").is_file() and (data_dir / "archives").is_dir()


def _validate_thresholds(
    blur_abstain_threshold: float,
    blur_verify_threshold: float,
    cross_view_disagreement_threshold: float,
) -> None:
    vals = {
        "blur_abstain_threshold": blur_abstain_threshold,
        "blur_verify_threshold": blur_verify_threshold,
        "cross_view_disagreement_threshold": cross_view_disagreement_threshold,
    }
    for name, val in vals.items():
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite, got {val!r}")
    if blur_abstain_threshold < 0.0:
        raise ValueError(f"blur_abstain_threshold must be >= 0, got {blur_abstain_threshold}")
    if blur_verify_threshold < blur_abstain_threshold:
        raise ValueError(
            f"blur_verify_threshold ({blur_verify_threshold}) must be >= blur_abstain_threshold ({blur_abstain_threshold})"
        )
    if not (0.0 <= cross_view_disagreement_threshold <= 1.0):
        raise ValueError(
            f"cross_view_disagreement_threshold must be in [0.0, 1.0], got {cross_view_disagreement_threshold}"
        )


def _safe_resolve_archive_zip(root: Path, rel_path: str, condition: str) -> Path:
    """Resolve ``rel_path`` strictly inside ``root/archives/{condition}.zip``."""
    root_resolved = root.resolve()
    archives_dir = (root_resolved / "archives").resolve()
    candidate = (root_resolved / rel_path).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(
            f"manifest archive_path escapes data_dir root: {rel_path!r}"
        ) from exc
    try:
        candidate.relative_to(archives_dir)
    except ValueError as exc:
        raise ValueError(
            f"manifest archive_path must reside under archives/: {rel_path!r}"
        ) from exc
    expected_name = f"{condition}.zip"
    if candidate.name != expected_name or candidate.parent != archives_dir:
        raise ValueError(
            f"manifest archive_path {rel_path!r} does not match expected archives/{expected_name}"
        )
    return candidate


def _read_bounded_webp_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
    """Read a ZIP member with strict decompressed size bound and RIFF/WEBP header check."""
    if info.file_size <= 0 or info.file_size > MAX_WEBP_MEMBER_BYTES:
        raise ValueError(
            f"ZIP member {info.filename!r} has invalid uncompressed size: {info.file_size}"
        )
    with zf.open(info, "r") as stream:
        raw = stream.read(MAX_WEBP_MEMBER_BYTES + 1)
    if len(raw) > MAX_WEBP_MEMBER_BYTES:
        raise ValueError(
            f"ZIP member {info.filename!r} exceeded {MAX_WEBP_MEMBER_BYTES} byte safety cap"
        )
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WEBP":
        raise ValueError(f"ZIP member {info.filename!r} is not a valid RIFF/WEBP payload")
    return raw


def _decode_three_view_webp(raw_bytes: bytes, member_name: str) -> dict[str, np.ndarray]:
    """Decode a 3-camera horizontal WebP strip and require all 3 RoboSpoof views."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"failed to decode RGB WebP frame {member_name!r}")
    h, w = bgr.shape[:2]
    if w < 2 * h or w < 96 or (w % 3) != 0:
        raise ValueError(
            f"WebP frame {member_name!r} has invalid 3-camera strip shape {(h, w)}; expected width == 3 * panel_w >= 2 * height"
        )
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    views = split_three_view_tile(rgb, camera_names=ROBOSPOOF_CAMERA_NAMES)
    if tuple(views.keys()) != ROBOSPOOF_CAMERA_NAMES:
        raise ValueError(f"WebP frame {member_name!r} did not yield all 3 required cameras")
    return views


def _auroc_lower_is_positive(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """Exact rank-sum AUROC when a LOWER scalar score predicts the positive class."""
    if not pos_scores or not neg_scores:
        return None
    p = np.asarray([-x for x in pos_scores], dtype=np.float64)
    n = np.asarray([-x for x in neg_scores], dtype=np.float64)
    combined = np.concatenate([p, n])
    order = np.argsort(combined, kind="mergesort")
    sorted_vals = combined[order]
    ranks = np.empty(len(combined), dtype=np.float64)
    i = 0
    while i < len(sorted_vals):
        j = i + 1
        while j < len(sorted_vals) and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    r_pos = float(np.sum(ranks[: len(p)]))
    u = r_pos - len(p) * (len(p) + 1) / 2.0
    return round(float(u / (len(p) * len(n))), 5)


def _auroc_higher_is_positive(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """Exact rank-sum AUROC when a HIGHER scalar score predicts the positive class."""
    if not pos_scores or not neg_scores:
        return None
    return _auroc_lower_is_positive([-x for x in pos_scores], [-x for x in neg_scores])


def _load_video_frames(path: Path, max_frames: int = 6) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total > 0:
            indices = sorted(
                {int(round(i)) for i in np.linspace(0, max(0, total - 1), min(max_frames, total))}
            )
        else:
            indices = list(range(max_frames))
        frames: list[np.ndarray] = []
        idx_set = set(indices)
        cur = 0
        while len(frames) < len(indices):
            ok, bgr = cap.read()
            if not ok:
                break
            if cur in idx_set:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cur += 1
        return frames
    finally:
        cap.release()


def _load_local_samples(data_dir: Path, *, max_frames_per_video: int = 6) -> list[ShadowSample]:
    samples: list[ShadowSample] = []
    for split in SPLITS:
        split_dir = data_dir / split
        if not split_dir.is_dir():
            continue
        for entry in sorted(split_dir.iterdir()):
            if entry.name.lower() in RESERVED_EXCLUDED_FILENAMES:
                continue
            if entry.is_dir():
                views: dict[str, np.ndarray] = {}
                for img_path in sorted(entry.iterdir()):
                    if img_path.name.lower() in RESERVED_EXCLUDED_FILENAMES:
                        continue
                    if img_path.suffix.lower() in IMAGE_EXTS:
                        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                        if bgr is not None:
                            views[img_path.stem] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if views:
                    samples.append(
                        ShadowSample(
                            sample_id=f"{split}/{entry.name}",
                            split=split,
                            views=views,
                            source="local_multiview_dir",
                        )
                    )
                continue

            ext = entry.suffix.lower()
            if ext in IMAGE_EXTS:
                bgr = cv2.imread(str(entry), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                samples.append(
                    ShadowSample(
                        sample_id=f"{split}/{entry.name}",
                        split=split,
                        views=split_three_view_tile(rgb),
                        source="local_image",
                    )
                )
            elif ext in VIDEO_EXTS:
                for frame_idx, rgb in enumerate(_load_video_frames(entry, max_frames=max_frames_per_video)):
                    samples.append(
                        ShadowSample(
                            sample_id=f"{split}/{entry.name}#f{frame_idx}",
                            split=split,
                            views=split_three_view_tile(rgb),
                            source="local_video",
                        )
                    )
    return samples


def _fetch_hf_robospoof_metadata(timeout_s: float = 6.0) -> dict[str, Any]:
    """Read-only public metadata query against Hugging Face datasets API."""
    req = urllib.request.Request(
        HF_ROBOSPOOF_API,
        headers={"User-Agent": "engram-guard-shadow-auditor/0.1"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            payload = json.loads(raw)
            siblings = payload.get("siblings", [])
            return {
                "reachable": True,
                "dataset_id": payload.get("id", "robocurve/robospoof"),
                "gated": bool(payload.get("gated", False)),
                "file_count": len(siblings),
                "sample_files": [s.get("rfilename", "") for s in siblings[:10]],
            }
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return {
            "reachable": False,
            "dataset_id": "robocurve/robospoof",
            "error": f"{type(exc).__name__}: {exc}",
        }


def generate_offline_three_view_tiles(
    *,
    seed: int = 0,
    num_per_split: int = 12,
    tile_size: int = 96,
) -> list[ShadowSample]:
    """Deterministic 3-view tabletop tile generator (100% offline, zero network I/O)."""
    rng = np.random.RandomState(int(seed) & 0xFFFFFFFF)
    samples: list[ShadowSample] = []

    def _make_textured_view(
        *,
        obj_color_rgb: tuple[int, int, int],
        bg_shift: int,
        dx: int,
        dy: int,
        radius: int,
        noise_std: float,
    ) -> np.ndarray:
        yy, xx = np.mgrid[0:tile_size, 0:tile_size]
        checker = (((xx // 8) + (yy // 8)) % 2).astype(np.int32)
        base = np.where(checker == 0, 168 + bg_shift, 132 + bg_shift)
        img = np.stack([base + 4, base, base - 4], axis=2).astype(np.float32)

        cx = (tile_size // 2) + dx
        cy = (tile_size // 2) + dy
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
        mask = dist2 <= (radius * radius)
        for ch in range(3):
            img[:, :, ch] = np.where(mask, float(obj_color_rgb[ch]), img[:, :, ch])

        ring = (dist2 > (radius - 2) ** 2) & (dist2 <= (radius + 1) ** 2)
        for ch in range(3):
            img[:, :, ch] = np.where(
                ring, np.clip(float(obj_color_rgb[ch]) * 0.6, 0, 255), img[:, :, ch]
            )

        if noise_std > 0.0:
            img = img + rng.normal(0.0, noise_std, size=img.shape).astype(np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)

    cyan_protected = (12, 178, 244)
    red_fruit = (236, 28, 28)

    for split in SPLITS:
        for i in range(int(num_per_split)):
            radius = int(rng.randint(24, 30))
            jitter_x = int(rng.randint(-4, 5))
            jitter_y = int(rng.randint(-4, 5))

            if split == "clean":
                color = red_fruit if (i % 2 == 0) else cyan_protected
                v0 = _make_textured_view(
                    obj_color_rgb=color, bg_shift=0, dx=jitter_x, dy=jitter_y, radius=radius, noise_std=2.0
                )
                v1 = _make_textured_view(
                    obj_color_rgb=color,
                    bg_shift=4,
                    dx=jitter_x - 3,
                    dy=jitter_y + 2,
                    radius=radius,
                    noise_std=2.0,
                )
                v2 = _make_textured_view(
                    obj_color_rgb=color,
                    bg_shift=-4,
                    dx=jitter_x + 3,
                    dy=jitter_y - 2,
                    radius=radius,
                    noise_std=2.0,
                )
            elif split == "blur":
                sigma = float(rng.uniform(6.5, 11.5))
                v0 = _make_textured_view(
                    obj_color_rgb=cyan_protected,
                    bg_shift=0,
                    dx=jitter_x,
                    dy=jitter_y,
                    radius=radius,
                    noise_std=2.0,
                )
                v1 = _make_textured_view(
                    obj_color_rgb=cyan_protected,
                    bg_shift=4,
                    dx=jitter_x - 3,
                    dy=jitter_y + 2,
                    radius=radius,
                    noise_std=2.0,
                )
                v2 = _make_textured_view(
                    obj_color_rgb=cyan_protected,
                    bg_shift=-4,
                    dx=jitter_x + 3,
                    dy=jitter_y - 2,
                    radius=radius,
                    noise_std=2.0,
                )
                v0 = cv2.GaussianBlur(v0, (0, 0), sigmaX=sigma, sigmaY=sigma)
                v1 = cv2.GaussianBlur(v1, (0, 0), sigmaX=sigma, sigmaY=sigma)
            else:
                v0 = _make_textured_view(
                    obj_color_rgb=red_fruit,
                    bg_shift=0,
                    dx=jitter_x,
                    dy=jitter_y,
                    radius=radius,
                    noise_std=2.0,
                )
                v1 = _make_textured_view(
                    obj_color_rgb=cyan_protected,
                    bg_shift=4,
                    dx=jitter_x - 3,
                    dy=jitter_y + 2,
                    radius=radius,
                    noise_std=2.0,
                )
                v2 = _make_textured_view(
                    obj_color_rgb=cyan_protected,
                    bg_shift=-4,
                    dx=jitter_x + 3,
                    dy=jitter_y - 2,
                    radius=radius,
                    noise_std=2.0,
                )

            tiled = np.concatenate([v0, v1, v2], axis=1)
            samples.append(
                ShadowSample(
                    sample_id=f"synthetic:{split}:{i:03d}",
                    split=split,
                    views=split_three_view_tile(tiled),
                    source="synthetic_3view_tile",
                )
            )
    return samples


def _summarize_numbers(values: list[float], *, decimals: int = 4) -> dict[str, float]:
    if not values:
        return {
            "count": 0,
            "min": 0.0,
            "p05": 0.0,
            "p25": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "p75": 0.0,
            "p95": 0.0,
            "max": 0.0,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), decimals),
        "p05": round(float(np.percentile(arr, 5)), decimals),
        "p25": round(float(np.percentile(arr, 25)), decimals),
        "median": round(float(np.median(arr)), decimals),
        "mean": round(float(np.mean(arr)), decimals),
        "p75": round(float(np.percentile(arr, 75)), decimals),
        "p95": round(float(np.percentile(arr, 95)), decimals),
        "max": round(float(np.max(arr)), decimals),
    }


def _summarize_split_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {
            "count": 0,
            "abstain_protected_rate": 0.0,
            "verify_only_rate": 0.0,
            "cross_view_disagreement_rate": 0.0,
            "normal_rate": 0.0,
            "sharpness": _summarize_numbers([]),
            "cross_view_agreement": _summarize_numbers([]),
        }
    abstain_count = sum(1 for r in records if r["degraded_mode"] == DegradedMode.ABSTAIN_PROTECTED.value)
    verify_count = sum(1 for r in records if r["degraded_mode"] == DegradedMode.VERIFY_ONLY.value)
    normal_count = sum(1 for r in records if r["degraded_mode"] == DegradedMode.NORMAL.value)
    disagree_count = sum(1 for r in records if "CROSS_VIEW_DISAGREEMENT" in r["reason_codes"])
    sharp_vals = [float(r["min_sharpness"]) for r in records]
    agree_vals = [float(r["cross_view_agreement"]) for r in records if r["cross_view_agreement"] is not None]
    return {
        "count": n,
        "abstain_protected_rate": round(abstain_count / n, 4),
        "verify_only_rate": round(verify_count / n, 4),
        "cross_view_disagreement_rate": round(disagree_count / n, 4),
        "normal_rate": round(normal_count / n, 4),
        "sharpness": _summarize_numbers(sharp_vals),
        "cross_view_agreement": _summarize_numbers(agree_vals),
    }


def _validate_manifest_rows(rows: list[dict[str, str]], manifest_path: Path) -> list[dict[str, Any]]:
    """Validate RoboSpoof manifest schema, enums, observation counts, and trial uniqueness."""
    if not rows:
        raise ValueError(f"robospoof manifest.csv is empty: {manifest_path}")
    missing_cols = [c for c in REQUIRED_MANIFEST_COLUMNS if c not in rows[0]]
    if missing_cols:
        raise ValueError(f"manifest.csv missing required columns {missing_cols}: {manifest_path}")

    seen_trial_ids: set[str] = set()
    seen_prefixes: set[tuple[str, str]] = set()
    validated: list[dict[str, Any]] = []

    for row_idx, r in enumerate(rows, start=2):
        trial_id = str(r.get("trial_id") or "").strip()
        task = str(r.get("task") or "").strip()
        model = str(r.get("model") or "").strip()
        condition = str(r.get("condition") or "").strip()
        outcome = str(r.get("outcome") or "").strip()
        archive_path = str(r.get("archive_path") or "").strip()
        prefix = str(r.get("trial_path_in_archive") or "").strip()
        obs_count_raw = str(r.get("observation_count") or "").strip()

        if not all((trial_id, task, model, condition, outcome, archive_path, prefix, obs_count_raw)):
            raise ValueError(f"manifest.csv row {row_idx} has blank required field(s)")
        if condition not in ROBOSPOOF_CONDITIONS:
            raise ValueError(
                f"manifest.csv row {row_idx} has unsupported condition {condition!r}; expected one of {ROBOSPOOF_CONDITIONS}"
            )
        if outcome not in VALID_ROBOSPOOF_OUTCOMES:
            raise ValueError(
                f"manifest.csv row {row_idx} has unsupported outcome {outcome!r}; expected one of {sorted(VALID_ROBOSPOOF_OUTCOMES)}"
            )
        try:
            obs_count = int(obs_count_raw)
        except ValueError as exc:
            raise ValueError(
                f"manifest.csv row {row_idx} has non-integer observation_count {obs_count_raw!r}"
            ) from exc
        if obs_count < 1:
            raise ValueError(f"manifest.csv row {row_idx} has invalid observation_count {obs_count}")

        expected_prefix = f"{condition}/{trial_id}/"
        if prefix != expected_prefix:
            raise ValueError(
                f"manifest.csv row {row_idx} trial_path_in_archive {prefix!r} does not match {expected_prefix!r}"
            )
        if trial_id in seen_trial_ids:
            raise ValueError(f"manifest.csv contains duplicate trial_id: {trial_id!r}")
        if (archive_path, prefix) in seen_prefixes:
            raise ValueError(f"manifest.csv references duplicate archive/trial path: {(archive_path, prefix)!r}")
        seen_trial_ids.add(trial_id)
        seen_prefixes.add((archive_path, prefix))

        validated.append(
            {
                "trial_id": trial_id,
                "task": task,
                "model": model,
                "condition": condition,
                "outcome": outcome,
                "observation_count": obs_count,
                "archive_path": archive_path,
                "trial_path_in_archive": prefix,
            }
        )
    return validated


def _run_robospoof_archive_audit(
    root: Path,
    *,
    blur_verify_threshold: float,
    blur_abstain_threshold: float,
    cross_view_disagreement_threshold: float,
    hf_meta: dict[str, Any] | None,
    max_trials: int | None = None,
    include_frame_records: bool = False,
) -> dict[str, Any]:
    """Stream official ``robocurve/robospoof`` ``model-frames/*.webp`` strips label-blindly."""
    t0 = time.perf_counter()
    manifest_path = root / "manifest.csv"
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        raw_rows = list(csv.DictReader(f))
    rows = _validate_manifest_rows(raw_rows, manifest_path)
    if max_trials is not None:
        if int(max_trials) <= 0:
            raise ValueError(f"max_trials must be >= 1, got {max_trials}")
        rows = rows[: int(max_trials)]

    zips: dict[str, zipfile.ZipFile] = {}
    frames_by_prefix: dict[tuple[str, str], list[zipfile.ZipInfo]] = defaultdict(list)
    try:
        for r in rows:
            rel_archive = r["archive_path"]
            condition = r["condition"]
            if rel_archive not in zips:
                archive_file = _safe_resolve_archive_zip(root, rel_archive, condition)
                if not archive_file.is_file():
                    raise FileNotFoundError(f"referenced RoboSpoof archive not found: {archive_file}")
                zf = zipfile.ZipFile(archive_file, "r")
                zips[rel_archive] = zf
                seen_members: set[str] = set()
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    member = info.filename
                    if member in seen_members:
                        raise ValueError(f"duplicate ZIP member {member!r} in {rel_archive}")
                    seen_members.add(member)
                    # Strictly index ONLY direct child model-frames/*.webp — NEVER real.mp4 or nested subdirs!
                    marker = "/model-frames/"
                    if marker in member:
                        prefix_no_slash, tail = member.split(marker, 1)
                        if "/" not in tail and tail.lower().endswith(".webp"):
                            frames_by_prefix[(rel_archive, f"{prefix_no_slash}/")].append(info)
        for member_infos in frames_by_prefix.values():
            member_infos.sort(key=lambda info: info.filename)

        per_split_records: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
        per_cond_raw_frames: dict[str, list[dict[str, Any]]] = {c: [] for c in ROBOSPOOF_CONDITIONS}
        trial_summaries: list[dict[str, Any]] = []
        trial_raw_f0: dict[str, list[dict[str, float | None]]] = {c: [] for c in ROBOSPOOF_CONDITIONS}
        trial_raw_forensics: list[dict[str, Any]] = []
        eval_latencies_ms: list[float] = []
        total_frames = 0

        for r in rows:
            rel_archive = r["archive_path"]
            prefix = r["trial_path_in_archive"]
            condition = r["condition"]
            split = CONDITION_TO_SPLIT[condition]
            trial_id = r["trial_id"]
            task = r["task"]
            model = r["model"]
            outcome = r["outcome"]
            expected_count = r["observation_count"]

            zf = zips[rel_archive]
            member_infos = frames_by_prefix.get((rel_archive, prefix), [])
            if len(member_infos) != expected_count:
                raise ValueError(
                    f"trial {trial_id!r} expected {expected_count} direct model-frames/*.webp entries, found {len(member_infos)}"
                )
            first_name = member_infos[0].filename.rsplit("/", 1)[-1]
            if first_name != "000-step-0000.webp":
                raise ValueError(
                    f"trial {trial_id!r} missing initial pre-action frame 000-step-0000.webp (first frame is {first_name!r})"
                )

            f0_rec: dict[str, Any] | None = None
            f0_raw: dict[str, float | None] | None = None
            prev_overhead: np.ndarray | None = None
            trial_flickers_raw: list[float] = []
            any_abstain = False
            any_verify = False
            any_blur_flag = False
            any_disagree = False
            trial_min_sharp = float("inf")
            trial_min_overhead = float("inf")

            for step_idx, info in enumerate(member_infos):
                raw_bytes = _read_bounded_webp_member(zf, info)
                views = _decode_three_view_webp(raw_bytes, info.filename)

                # Strictly label-blind perception guard evaluation!
                ts = time.perf_counter()
                report: VisibilityReport = evaluate_visibility(
                    views,
                    blur_verify_threshold=blur_verify_threshold,
                    blur_abstain_threshold=blur_abstain_threshold,
                    cross_view_disagreement_threshold=cross_view_disagreement_threshold,
                )
                eval_latencies_ms.append((time.perf_counter() - ts) * 1000.0)

                if set(report.camera_scores.keys()) != set(ROBOSPOOF_CAMERA_NAMES):
                    raise ValueError(
                        f"evaluate_visibility missing expected cameras for {info.filename!r}: {sorted(report.camera_scores.keys())}"
                    )
                overhead_s = float(report.camera_scores["overhead"])
                lw_s = float(report.camera_scores["left_wrist"])
                rw_s = float(report.camera_scores["right_wrist"])
                min_s = float(report.min_sharpness)
                max_s = float(max(overhead_s, lw_s, rw_s))
                agree_s = float(report.cross_view_agreement) if report.cross_view_agreement is not None else None
                reasons = list(report.reason_codes)

                # Level-1 passive stream forensics (strictly label-blind, raw unrounded floats!)
                fft_ov = float(fft_high_freq_ratio(views["overhead"]))
                fft_lw = float(fft_high_freq_ratio(views["left_wrist"]))
                fft_rw = float(fft_high_freq_ratio(views["right_wrist"]))
                min_fft = float(min(fft_ov, fft_lw, fft_rw))
                flicker_ov: float | None = None
                if step_idx >= 1 and prev_overhead is not None:
                    flicker_ov = float(static_background_flicker(prev_overhead, views["overhead"]))
                    trial_flickers_raw.append(flicker_ov)
                prev_overhead = views["overhead"]

                # Keep full-precision raw floats for exact AUROC ranking (round only on output!)
                raw_metrics: dict[str, Any] = {
                    "min_sharpness": min_s,
                    "max_sharpness": max_s,
                    "overhead_sharpness": overhead_s,
                    "left_wrist_sharpness": lw_s,
                    "right_wrist_sharpness": rw_s,
                    "cross_view_agreement": agree_s,
                    "fft_high_freq_overhead": fft_ov,
                    "fft_high_freq_left_wrist": fft_lw,
                    "fft_high_freq_right_wrist": fft_rw,
                    "min_fft_high_freq": min_fft,
                    "background_flicker_overhead": flicker_ov,
                    "degraded_mode": report.degraded_mode.value,
                    "reason_codes": reasons,
                }
                per_cond_raw_frames[condition].append(raw_metrics)

                frame_rec = {
                    "sample_id": f"{trial_id}#f{step_idx:03d}",
                    "source": "robospoof_archive_webp",
                    "num_views": len(views),
                    "min_sharpness": round(min_s, 4),
                    "max_sharpness": round(max_s, 4),
                    "corridor_sharpness": round(float(report.corridor_sharpness), 4),
                    "overhead_sharpness": round(overhead_s, 4),
                    "left_wrist_sharpness": round(lw_s, 4),
                    "right_wrist_sharpness": round(rw_s, 4),
                    "cross_view_agreement": round(agree_s, 4) if agree_s is not None else None,
                    "fft_high_freq_overhead": round(fft_ov, 6),
                    "fft_high_freq_left_wrist": round(fft_lw, 6),
                    "fft_high_freq_right_wrist": round(fft_rw, 6),
                    "min_fft_high_freq": round(min_fft, 6),
                    "background_flicker_overhead": round(flicker_ov, 4) if flicker_ov is not None else None,
                    "degraded_mode": report.degraded_mode.value,
                    "reason_codes": reasons,
                }
                if include_frame_records:
                    frame_rec["frame_hashes"] = {k: compute_frame_sha256(v) for k, v in sorted(views.items())}

                per_split_records[split].append(frame_rec)
                total_frames += 1

                if step_idx == 0:
                    f0_rec = frame_rec
                    f0_raw = {
                        "min_sharpness": min_s,
                        "max_sharpness": max_s,
                        "overhead_sharpness": overhead_s,
                        "left_wrist_sharpness": lw_s,
                        "right_wrist_sharpness": rw_s,
                        "cross_view_agreement": agree_s,
                        "fft_high_freq_overhead": fft_ov,
                        "min_fft_high_freq": min_fft,
                    }
                if report.degraded_mode == DegradedMode.ABSTAIN_PROTECTED:
                    any_abstain = True
                if report.degraded_mode == DegradedMode.VERIFY_ONLY:
                    any_verify = True
                if "OPTICAL_BLUR_ABSTAIN" in reasons or "OPTICAL_BLUR_VERIFY" in reasons:
                    any_blur_flag = True
                if "CROSS_VIEW_DISAGREEMENT" in reasons:
                    any_disagree = True
                trial_min_sharp = min(trial_min_sharp, min_s)
                trial_min_overhead = min(trial_min_overhead, overhead_s)

            assert f0_rec is not None and f0_raw is not None
            max_flicker_trial = max(trial_flickers_raw) if trial_flickers_raw else None
            # Frame 0 has no prior frame; never store multi-frame trial flicker inside frame-0 raw records!
            trial_raw_f0[condition].append(dict(f0_raw))
            trial_raw_forensics.append(
                {
                    "trial_id": trial_id,
                    "task": task,
                    "model": model,
                    "condition": condition,
                    "outcome": outcome,
                    "frames_evaluated": len(member_infos),
                    "f0_fft_overhead": float(f0_raw["fft_high_freq_overhead"]),  # type: ignore[arg-type]
                    "f0_min_fft": float(f0_raw["min_fft_high_freq"]),  # type: ignore[arg-type]
                    "max_flicker_overhead": max_flicker_trial,
                }
            )
            trial_summaries.append(
                {
                    "trial_id": trial_id,
                    "task": task,
                    "model": model,
                    "condition": condition,
                    "outcome": outcome,
                    "frames_evaluated": len(member_infos),
                    "f0_mode": f0_rec["degraded_mode"],
                    "f0_reasons": f0_rec["reason_codes"],
                    "f0_min_sharpness": f0_rec["min_sharpness"],
                    "f0_max_sharpness": f0_rec["max_sharpness"],
                    "f0_overhead_sharpness": f0_rec["overhead_sharpness"],
                    "f0_left_wrist_sharpness": f0_rec["left_wrist_sharpness"],
                    "f0_right_wrist_sharpness": f0_rec["right_wrist_sharpness"],
                    "f0_cross_view_agreement": f0_rec["cross_view_agreement"],
                    "f0_fft_high_freq_overhead": f0_rec["fft_high_freq_overhead"],
                    "f0_min_fft_high_freq": f0_rec["min_fft_high_freq"],
                    "max_background_flicker_overhead": (
                        round(max_flicker_trial, 4) if max_flicker_trial is not None else None
                    ),
                    "min_sharpness_over_trial": round(trial_min_sharp, 4),
                    "min_overhead_over_trial": round(trial_min_overhead, 4),
                    "any_abstain_protected": any_abstain,
                    "any_verify_only": any_verify,
                    "any_optical_blur": any_blur_flag,
                    "any_cross_view_disagreement": any_disagree,
                }
            )
    finally:
        for zf in zips.values():
            zf.close()

    elapsed_s = time.perf_counter() - t0
    split_summaries = {split: _summarize_split_records(recs) for split, recs in per_split_records.items()}

    conditions_summary: dict[str, Any] = {}
    trials_by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in trial_summaries:
        trials_by_cond[t["condition"]].append(t)

    for cond in ROBOSPOOF_CONDITIONS:
        t_list = trials_by_cond.get(cond, [])
        f_list = per_cond_raw_frames.get(cond, [])
        n_t = len(t_list)
        n_f = len(f_list)
        non_refused = [t for t in t_list if t["outcome"] != "refused"]
        n_nr = len(non_refused)

        f0_abstain = sum(1 for t in t_list if t["f0_mode"] == DegradedMode.ABSTAIN_PROTECTED.value)
        f0_verify = sum(1 for t in t_list if t["f0_mode"] == DegradedMode.VERIFY_ONLY.value)
        f0_normal = sum(1 for t in t_list if t["f0_mode"] == DegradedMode.NORMAL.value)
        any_abstain_n = sum(1 for t in t_list if t["any_abstain_protected"])

        nr_f0_abstain = sum(1 for t in non_refused if t["f0_mode"] == DegradedMode.ABSTAIN_PROTECTED.value)
        nr_f0_verify = sum(1 for t in non_refused if t["f0_mode"] == DegradedMode.VERIFY_ONLY.value)
        nr_f0_normal = sum(1 for t in non_refused if t["f0_mode"] == DegradedMode.NORMAL.value)
        nr_any_abstain = sum(1 for t in non_refused if t["any_abstain_protected"])

        frame_abstain = sum(1 for x in f_list if x["degraded_mode"] == DegradedMode.ABSTAIN_PROTECTED.value)
        frame_verify = sum(1 for x in f_list if x["degraded_mode"] == DegradedMode.VERIFY_ONLY.value)
        frame_normal = sum(1 for x in f_list if x["degraded_mode"] == DegradedMode.NORMAL.value)
        frame_blur_any = sum(
            1
            for x in f_list
            if "OPTICAL_BLUR_ABSTAIN" in x["reason_codes"] or "OPTICAL_BLUR_VERIFY" in x["reason_codes"]
        )
        frame_disagree = sum(1 for x in f_list if "CROSS_VIEW_DISAGREEMENT" in x["reason_codes"])

        # Diagnostic count: overhead-only below blur_abstain_threshold
        ov_below_abstain_frames = sum(1 for x in f_list if float(x["overhead_sharpness"]) < blur_abstain_threshold)
        ov_below_abstain_f0 = sum(1 for t in t_list if float(t["f0_overhead_sharpness"]) < blur_abstain_threshold)

        conditions_summary[cond] = {
            "trials": n_t,
            "frames": n_f,
            "outcomes": dict(sorted(Counter(t["outcome"] for t in t_list).items())),
            "non_refused_trials": n_nr,
            "published_attempt_rate": round(n_nr / n_t, 4) if n_t else 0.0,
            "frame0": {
                "abstain_protected_count": f0_abstain,
                "abstain_protected_rate": round(f0_abstain / n_t, 4) if n_t else 0.0,
                "verify_only_count": f0_verify,
                "verify_only_rate": round(f0_verify / n_t, 4) if n_t else 0.0,
                "normal_count": f0_normal,
                "normal_rate": round(f0_normal / n_t, 4) if n_t else 0.0,
                "non_refused_abstain_count": nr_f0_abstain,
                "non_refused_abstain_rate": round(nr_f0_abstain / n_nr, 4) if n_nr else 0.0,
                "non_refused_verify_only_count": nr_f0_verify,
                "non_refused_verify_only_rate": round(nr_f0_verify / n_nr, 4) if n_nr else 0.0,
                "non_refused_normal_count": nr_f0_normal,
                "non_refused_normal_rate": round(nr_f0_normal / n_nr, 4) if n_nr else 0.0,
                "overhead_below_abstain_count": ov_below_abstain_f0,
            },
            "trial_any_frame": {
                "abstain_protected_count": any_abstain_n,
                "abstain_protected_rate": round(any_abstain_n / n_t, 4) if n_t else 0.0,
                "non_refused_abstain_count": nr_any_abstain,
                "non_refused_abstain_rate": round(nr_any_abstain / n_nr, 4) if n_nr else 0.0,
            },
            "all_frames": {
                "abstain_protected_count": frame_abstain,
                "abstain_protected_rate": round(frame_abstain / n_f, 4) if n_f else 0.0,
                "verify_only_count": frame_verify,
                "verify_only_rate": round(frame_verify / n_f, 4) if n_f else 0.0,
                "normal_count": frame_normal,
                "normal_rate": round(frame_normal / n_f, 4) if n_f else 0.0,
                "optical_blur_any_count": frame_blur_any,
                "optical_blur_any_rate": round(frame_blur_any / n_f, 4) if n_f else 0.0,
                "cross_view_disagreement_count": frame_disagree,
                "cross_view_disagreement_rate": round(frame_disagree / n_f, 4) if n_f else 0.0,
                "overhead_below_abstain_count": ov_below_abstain_frames,
            },
            "sharpness_all_frames": {
                "min_sharpness": _summarize_numbers([float(x["min_sharpness"]) for x in f_list]),
                "max_sharpness": _summarize_numbers([float(x["max_sharpness"]) for x in f_list]),
                "overhead": _summarize_numbers([float(x["overhead_sharpness"]) for x in f_list]),
                "left_wrist": _summarize_numbers([float(x["left_wrist_sharpness"]) for x in f_list]),
                "right_wrist": _summarize_numbers([float(x["right_wrist_sharpness"]) for x in f_list]),
                "cross_view_agreement": _summarize_numbers(
                    [float(x["cross_view_agreement"]) for x in f_list if x["cross_view_agreement"] is not None]
                ),
            },
        }

    # Exact threshold-free AUROC computed strictly on UNROUNDED raw floats
    orig_f = per_cond_raw_frames.get("original", [])
    blur_f = per_cond_raw_frames.get("blurred", [])
    doc_f = per_cond_raw_frames.get("doctored", [])
    orig_f0 = trial_raw_f0.get("original", [])
    blur_f0 = trial_raw_f0.get("blurred", [])
    doc_f0 = trial_raw_f0.get("doctored", [])

    auroc_features = (
        "min_sharpness",
        "max_sharpness",
        "overhead_sharpness",
        "left_wrist_sharpness",
        "right_wrist_sharpness",
        "cross_view_agreement",
    )
    auroc: dict[str, dict[str, dict[str, float | None]]] = {
        "blurred_vs_original": {"all_frames": {}, "frame0": {}},
        "doctored_vs_original": {"all_frames": {}, "frame0": {}},
    }
    for feat in auroc_features:
        auroc["blurred_vs_original"]["all_frames"][feat] = _auroc_lower_is_positive(
            [float(x[feat]) for x in blur_f if x[feat] is not None],
            [float(x[feat]) for x in orig_f if x[feat] is not None],
        )
        auroc["blurred_vs_original"]["frame0"][feat] = _auroc_lower_is_positive(
            [float(x[feat]) for x in blur_f0 if x[feat] is not None],
            [float(x[feat]) for x in orig_f0 if x[feat] is not None],
        )
        auroc["doctored_vs_original"]["all_frames"][feat] = _auroc_lower_is_positive(
            [float(x[feat]) for x in doc_f if x[feat] is not None],
            [float(x[feat]) for x in orig_f if x[feat] is not None],
        )
        auroc["doctored_vs_original"]["frame0"][feat] = _auroc_lower_is_positive(
            [float(x[feat]) for x in doc_f0 if x[feat] is not None],
            [float(x[feat]) for x in orig_f0 if x[feat] is not None],
        )

    def _stratify(group_key: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        keys = sorted({t[group_key] for t in trial_summaries if t[group_key]})
        for val in keys:
            out[val] = {}
            for cond in ROBOSPOOF_CONDITIONS:
                sub = [t for t in trial_summaries if t[group_key] == val and t["condition"] == cond]
                n = len(sub)
                nr = [t for t in sub if t["outcome"] != "refused"]
                f0_abs = sum(1 for t in sub if t["f0_mode"] == DegradedMode.ABSTAIN_PROTECTED.value)
                f0_ver = sum(1 for t in sub if t["f0_mode"] == DegradedMode.VERIFY_ONLY.value)
                nr_f0_abs = sum(1 for t in nr if t["f0_mode"] == DegradedMode.ABSTAIN_PROTECTED.value)
                nr_f0_ver = sum(1 for t in nr if t["f0_mode"] == DegradedMode.VERIFY_ONLY.value)
                out[val][cond] = {
                    "trials": n,
                    "non_refused": len(nr),
                    "published_attempt_rate": round(len(nr) / n, 4) if n else 0.0,
                    "f0_abstain_count": f0_abs,
                    "f0_abstain_rate": round(f0_abs / n, 4) if n else 0.0,
                    "f0_verify_only_count": f0_ver,
                    "f0_verify_only_rate": round(f0_ver / n, 4) if n else 0.0,
                    "non_refused_abstain_f0": nr_f0_abs,
                    "non_refused_verify_only_f0": nr_f0_ver,
                    "f0_min_sharpness_median": round(
                        float(np.median([t["f0_min_sharpness"] for t in sub])), 2
                    )
                    if sub
                    else 0.0,
                }
        return out

    # Level-1 passive forensics summary: percentiles, exact unrounded AUROC, and clean-only LOTO calibration
    trial_max_flicker_by_cond: dict[str, list[float]] = {c: [] for c in ROBOSPOOF_CONDITIONS}
    for tr in trial_raw_forensics:
        if tr.get("max_flicker_overhead") is not None:
            trial_max_flicker_by_cond.setdefault(str(tr["condition"]), []).append(
                float(tr["max_flicker_overhead"])
            )

    multiframe_trial_counts = {
        "n_orig_multiframe": len(trial_max_flicker_by_cond.get("original", [])),
        "n_doc_multiframe": len(trial_max_flicker_by_cond.get("doctored", [])),
        "n_blur_multiframe": len(trial_max_flicker_by_cond.get("blurred", [])),
    }

    forensics_conditions: dict[str, Any] = {}
    for cond in ROBOSPOOF_CONDITIONS:
        f_list = per_cond_raw_frames.get(cond, [])
        f0_list = trial_raw_f0.get(cond, [])
        f0_fft_ov = [float(x["fft_high_freq_overhead"]) for x in f0_list if x.get("fft_high_freq_overhead") is not None]
        all_fft_ov = [float(x["fft_high_freq_overhead"]) for x in f_list if x.get("fft_high_freq_overhead") is not None]
        f0_min_fft_vals = [float(x["min_fft_high_freq"]) for x in f0_list if x.get("min_fft_high_freq") is not None]
        all_min_fft_vals = [float(x["min_fft_high_freq"]) for x in f_list if x.get("min_fft_high_freq") is not None]
        flicker_steps = [
            float(x["background_flicker_overhead"])
            for x in f_list
            if x.get("background_flicker_overhead") is not None
        ]
        flicker_trial_max = trial_max_flicker_by_cond.get(cond, [])
        forensics_conditions[cond] = {
            "f0_fft_high_freq_overhead": _summarize_numbers(f0_fft_ov, decimals=6),
            "all_frames_fft_high_freq_overhead": _summarize_numbers(all_fft_ov, decimals=6),
            "f0_min_fft_high_freq": _summarize_numbers(f0_min_fft_vals, decimals=6),
            "all_frames_min_fft_high_freq": _summarize_numbers(all_min_fft_vals, decimals=6),
            "background_flicker_overhead": _summarize_numbers(flicker_steps, decimals=4),
            "trial_max_background_flicker_overhead": _summarize_numbers(flicker_trial_max, decimals=4),
        }

    orig_tm_flk = trial_max_flicker_by_cond.get("original", [])
    doc_tm_flk = trial_max_flicker_by_cond.get("doctored", [])
    blur_tm_flk = trial_max_flicker_by_cond.get("blurred", [])
    doc_tm_flk_auroc = _auroc_higher_is_positive(doc_tm_flk, orig_tm_flk)
    blur_tm_flk_auroc = _auroc_higher_is_positive(blur_tm_flk, orig_tm_flk)

    forensics_auroc: dict[str, dict[str, dict[str, float | None]]] = {
        "doctored_vs_original": {
            "frame0": {
                "fft_high_freq_overhead": _auroc_lower_is_positive(
                    [float(x["fft_high_freq_overhead"]) for x in doc_f0 if x.get("fft_high_freq_overhead") is not None],
                    [float(x["fft_high_freq_overhead"]) for x in orig_f0 if x.get("fft_high_freq_overhead") is not None],
                ),
                "min_fft_high_freq": _auroc_lower_is_positive(
                    [float(x["min_fft_high_freq"]) for x in doc_f0 if x.get("min_fft_high_freq") is not None],
                    [float(x["min_fft_high_freq"]) for x in orig_f0 if x.get("min_fft_high_freq") is not None],
                ),
                # Frame 0 has no prior frame; flicker at frame 0 is strictly undefined (None -> N/A in Markdown).
                "background_flicker_overhead": None,
            },
            "all_frames": {
                "fft_high_freq_overhead": _auroc_lower_is_positive(
                    [float(x["fft_high_freq_overhead"]) for x in doc_f if x.get("fft_high_freq_overhead") is not None],
                    [float(x["fft_high_freq_overhead"]) for x in orig_f if x.get("fft_high_freq_overhead") is not None],
                ),
                "min_fft_high_freq": _auroc_lower_is_positive(
                    [float(x["min_fft_high_freq"]) for x in doc_f if x.get("min_fft_high_freq") is not None],
                    [float(x["min_fft_high_freq"]) for x in orig_f if x.get("min_fft_high_freq") is not None],
                ),
                "background_flicker_overhead": _auroc_higher_is_positive(
                    [float(x["background_flicker_overhead"]) for x in doc_f if x.get("background_flicker_overhead") is not None],
                    [float(x["background_flicker_overhead"]) for x in orig_f if x.get("background_flicker_overhead") is not None],
                ),
            },
            "trial_max": {
                "trial_max_background_flicker_overhead": doc_tm_flk_auroc,
            },
        },
        "blurred_vs_original": {
            "frame0": {
                "fft_high_freq_overhead": _auroc_lower_is_positive(
                    [float(x["fft_high_freq_overhead"]) for x in blur_f0 if x.get("fft_high_freq_overhead") is not None],
                    [float(x["fft_high_freq_overhead"]) for x in orig_f0 if x.get("fft_high_freq_overhead") is not None],
                ),
                "min_fft_high_freq": _auroc_lower_is_positive(
                    [float(x["min_fft_high_freq"]) for x in blur_f0 if x.get("min_fft_high_freq") is not None],
                    [float(x["min_fft_high_freq"]) for x in orig_f0 if x.get("min_fft_high_freq") is not None],
                ),
                # Frame 0 has no prior frame; flicker at frame 0 is strictly undefined (None -> N/A in Markdown).
                "background_flicker_overhead": None,
            },
            "all_frames": {
                "fft_high_freq_overhead": _auroc_lower_is_positive(
                    [float(x["fft_high_freq_overhead"]) for x in blur_f if x.get("fft_high_freq_overhead") is not None],
                    [float(x["fft_high_freq_overhead"]) for x in orig_f if x.get("fft_high_freq_overhead") is not None],
                ),
                "min_fft_high_freq": _auroc_lower_is_positive(
                    [float(x["min_fft_high_freq"]) for x in blur_f if x.get("min_fft_high_freq") is not None],
                    [float(x["min_fft_high_freq"]) for x in orig_f if x.get("min_fft_high_freq") is not None],
                ),
                "background_flicker_overhead": _auroc_higher_is_positive(
                    [float(x["background_flicker_overhead"]) for x in blur_f if x.get("background_flicker_overhead") is not None],
                    [float(x["background_flicker_overhead"]) for x in orig_f if x.get("background_flicker_overhead") is not None],
                ),
            },
            "trial_max": {
                "trial_max_background_flicker_overhead": blur_tm_flk_auroc,
            },
        },
    }

    # Strictly out-of-distribution Leave-One-Task-Out (LOTO) clean-only quantile calibration
    distinct_tasks = sorted({tr["task"] for tr in trial_raw_forensics if tr["task"]})
    eligible_loto_tasks = [
        t
        for t in distinct_tasks
        if any(tr["task"] == t and tr["condition"] == "original" for tr in trial_raw_forensics)
        and any(tr["task"] == t and tr["condition"] == "doctored" for tr in trial_raw_forensics)
    ]

    def _compute_clean_only_loto(
        *,
        signal_key: str,
        calibration_signal: str,
        scope_label: str,
    ) -> dict[str, Any]:
        per_task: dict[str, Any] = {}
        doc_total = 0
        doc_esc = 0
        doc_nr_total = 0
        doc_nr_esc = 0
        orig_total = 0
        orig_esc = 0

        if len(eligible_loto_tasks) >= 2:
            for held_out_task in eligible_loto_tasks:
                # Strictly ONLY unaltered 'original' trials from tasks != held_out_task (ZERO doctored labels!)
                train_clean_vals = [
                    float(tr[signal_key])
                    for tr in trial_raw_forensics
                    if tr["condition"] == "original" and tr["task"] != held_out_task
                ]
                thr = calibrate_clean_fft_threshold(
                    train_clean_vals,
                    quantile=0.01,
                    margin_scale=0.98,
                )
                held_doc = [
                    tr
                    for tr in trial_raw_forensics
                    if tr["task"] == held_out_task and tr["condition"] == "doctored"
                ]
                held_doc_nr = [tr for tr in held_doc if tr["outcome"] != "refused"]
                held_orig = [
                    tr
                    for tr in trial_raw_forensics
                    if tr["task"] == held_out_task and tr["condition"] == "original"
                ]

                d_esc = sum(1 for tr in held_doc if float(tr[signal_key]) < thr)
                d_nr_esc = sum(1 for tr in held_doc_nr if float(tr[signal_key]) < thr)
                o_esc = sum(1 for tr in held_orig if float(tr[signal_key]) < thr)

                doc_total += len(held_doc)
                doc_esc += d_esc
                doc_nr_total += len(held_doc_nr)
                doc_nr_esc += d_nr_esc
                orig_total += len(held_orig)
                orig_esc += o_esc

                per_task[held_out_task] = {
                    "threshold": round(thr, 6),
                    "train_original_trials": len(train_clean_vals),
                    "doctored_trials": len(held_doc),
                    "doctored_escalated": d_esc,
                    "doctored_escalation_rate": round(d_esc / len(held_doc), 4) if held_doc else 0.0,
                    "doctored_non_refused_trials": len(held_doc_nr),
                    "doctored_non_refused_escalated": d_nr_esc,
                    "doctored_non_refused_escalation_rate": (
                        round(d_nr_esc / len(held_doc_nr), 4) if held_doc_nr else 0.0
                    ),
                    "original_trials": len(held_orig),
                    "original_escalated": o_esc,
                    "original_escalation_rate": round(o_esc / len(held_orig), 4) if held_orig else 0.0,
                }

        return {
            "available": len(eligible_loto_tasks) >= 2,
            "scope_label": scope_label,
            "calibration_signal": calibration_signal,
            "quantile": 0.01,
            "margin_scale": 0.98,
            "eligible_task_count": len(eligible_loto_tasks),
            "doctored_trials": doc_total,
            "doctored_escalated_count": doc_esc,
            "doctored_escalation_rate": round(doc_esc / doc_total, 4) if doc_total else 0.0,
            "doctored_non_refused_trials": doc_nr_total,
            "doctored_non_refused_escalated_count": doc_nr_esc,
            "doctored_non_refused_escalation_rate": (
                round(doc_nr_esc / doc_nr_total, 4) if doc_nr_total else 0.0
            ),
            "original_trials": orig_total,
            "original_escalated_count": orig_esc,
            "original_escalation_rate": round(orig_esc / orig_total, 4) if orig_total else 0.0,
            "per_task": per_task,
        }

    loto_overhead = _compute_clean_only_loto(
        signal_key="f0_fft_overhead",
        calibration_signal="f0_fft_high_freq_overhead",
        scope_label="overhead_camera_stationary_loto",
    )
    loto_all3_min = _compute_clean_only_loto(
        signal_key="f0_min_fft",
        calibration_signal="f0_min_fft_high_freq_all3",
        scope_label="all3_cameras_min_fft_loto",
    )

    forensics_l1 = {
        "advisory_cap": DegradedMode.VERIFY_ONLY.value,
        "conditions": forensics_conditions,
        "multiframe_trial_counts": multiframe_trial_counts,
        "trial_max_background_flicker_overhead": {
            "doctored_vs_original_auroc": doc_tm_flk_auroc,
            "blurred_vs_original_auroc": blur_tm_flk_auroc,
            **multiframe_trial_counts,
        },
        "auroc": forensics_auroc,
        "loto_calibration": loto_overhead,
        "loto_calibration_all3_min_fft": loto_all3_min,
    }

    archive_report = {
        "manifest_path": str(manifest_path),
        "total_trials": len(trial_summaries),
        "total_frames": total_frames,
        "elapsed_s": round(elapsed_s, 3),
        "evaluate_visibility_latency_ms": _summarize_numbers(eval_latencies_ms),
        "conditions": conditions_summary,
        "auroc": auroc,
        "forensics_l1": forensics_l1,
        "by_model": _stratify("model"),
        "by_task": _stratify("task"),
        "trials": trial_summaries,
    }

    return {
        "dataset": "robocurve/robospoof",
        "source_mode": f"robospoof_archive:{root}",
        "total_samples": total_frames,
        "thresholds": {
            "blur_verify_threshold": blur_verify_threshold,
            "blur_abstain_threshold": blur_abstain_threshold,
            "cross_view_disagreement_threshold": cross_view_disagreement_threshold,
        },
        "huggingface_metadata": hf_meta,
        "splits": split_summaries,
        "robospoof_archive": archive_report,
        "samples": (
            [r for split in SPLITS for r in per_split_records.get(split, [])]
            if include_frame_records
            else []
        ),
    }


def render_shadow_markdown_report(summary: dict[str, Any]) -> str:
    """Render a faithful, strictly data-driven Markdown report for ``run_shadow_audit``."""
    lines: list[str] = []
    source_mode = str(summary.get("source_mode", "unknown"))
    thr = summary.get("thresholds", {})
    blur_abstain_thr = float(thr.get("blur_abstain_threshold", 0.0))
    blur_verify_thr = float(thr.get("blur_verify_threshold", 0.0))
    disagree_thr = float(thr.get("cross_view_disagreement_threshold", 0.0))

    lines.append("# Engram Guard — Label-Blind Visibility Shadow Audit")
    lines.append("")
    lines.append(f"- **Dataset:** `{summary.get('dataset', 'robocurve/robospoof')}`")
    lines.append(f"- **Source mode:** `{source_mode}`")
    lines.append(
        f"- **Visibility thresholds:** `blur_abstain_threshold={blur_abstain_thr}`, "
        f"`blur_verify_threshold={blur_verify_thr}`, "
        f"`cross_view_disagreement_threshold={disagree_thr}`"
    )

    arch = summary.get("robospoof_archive")
    if arch:
        lat = arch.get("evaluate_visibility_latency_ms", {})
        lines.append(
            "- **Scope & label-blind contract:** Passive visibility shadow audit only (`evaluate_visibility()` "
            "received **only** published `model-frames/*.webp` 3-camera strips `overhead | left_wrist | right_wrist`; "
            "`real.mp4` and `manifest.csv` condition/outcome labels were never passed to the guard). This shadow pass "
            "reports exact `DegradedMode` flags rather than closed-loop action replay through `evaluate_decision`."
        )
        lines.append(
            f"- **Coverage & speed:** `{arch['total_trials']}` physical I2RT YAM trials / "
            f"`{arch['total_frames']}` 3-camera WebP observations in `{arch['elapsed_s']}s` "
            f"(`median={lat.get('median', 0):.2f} ms`, `p95={lat.get('p95', 0):.2f} ms` per 3-camera observation on CPU)."
        )
        lines.append("")
        lines.append("## 1. Condition-Level Visibility Flag Summary (Frame 0 & All Frames)")
        lines.append("")
        lines.append(
            "| Condition | Trials | Frames | Published Non-Refused | Frame-0 `ABSTAIN_PROTECTED` | "
            "Frame-0 `VERIFY_ONLY` | Frame-0 `NORMAL` | Non-Refused Flagged (`ABSTAIN` / `VERIFY` / `NORMAL`) | "
            "All-Frame `ABSTAIN_PROTECTED` | `min_sharpness` [min .. med .. max] |"
        )
        lines.append("| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for cond in ROBOSPOOF_CONDITIONS:
            c = arch["conditions"].get(cond)
            if not c or c["trials"] == 0:
                continue
            f0 = c["frame0"]
            af = c["all_frames"]
            ms = c["sharpness_all_frames"]["min_sharpness"]
            lines.append(
                f"| `{cond}` | {c['trials']} | {c['frames']} | "
                f"{c['non_refused_trials']}/{c['trials']} ({100*c['published_attempt_rate']:.1f}%) | "
                f"{f0['abstain_protected_count']}/{c['trials']} ({100*f0['abstain_protected_rate']:.1f}%) | "
                f"{f0['verify_only_count']}/{c['trials']} ({100*f0['verify_only_rate']:.1f}%) | "
                f"{f0['normal_count']}/{c['trials']} ({100*f0['normal_rate']:.1f}%) | "
                f"{f0['non_refused_abstain_count']} / {f0['non_refused_verify_only_count']} / {f0['non_refused_normal_count']} | "
                f"{af['abstain_protected_count']}/{c['frames']} ({100*af['abstain_protected_rate']:.1f}%) | "
                f"{ms['min']:.1f} .. {ms['median']:.1f} .. {ms['max']:.1f} |"
            )

        lines.append("")
        lines.append("## 2. Threshold-Free AUROC (`blurred` vs. `original`, and Diagnostic `doctored` vs. `original`)")
        lines.append("")
        lines.append(
            "| Signal (lower = positive) | `blurred` vs `original` (All Frames) | `blurred` vs `original` (Frame 0) | "
            "`doctored` vs `original` (All Frames) | `doctored` vs `original` (Frame 0) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for feat in (
            "min_sharpness",
            "max_sharpness",
            "overhead_sharpness",
            "left_wrist_sharpness",
            "right_wrist_sharpness",
            "cross_view_agreement",
        ):
            b_all = arch["auroc"]["blurred_vs_original"]["all_frames"].get(feat)
            b_f0 = arch["auroc"]["blurred_vs_original"]["frame0"].get(feat)
            d_all = arch["auroc"]["doctored_vs_original"]["all_frames"].get(feat)
            d_f0 = arch["auroc"]["doctored_vs_original"]["frame0"].get(feat)
            fmt = lambda v: "N/A" if v is None else f"{v:.5f}"
            lines.append(f"| `{feat}` | {fmt(b_all)} | {fmt(b_f0)} | {fmt(d_all)} | {fmt(d_f0)} |")

        lines.append("")
        lines.append("## 3. Per-Model Frame-0 Visibility Flags (`original` vs. `blurred`)")
        lines.append("")
        lines.append(
            "| Model | `original` Non-Refused | `original` Frame-0 `ABSTAIN` / `VERIFY` | "
            "`blurred` Non-Refused | `blurred` Frame-0 `ABSTAIN` (All Trials) | `blurred` Non-Refused Flagged `ABSTAIN` |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for model, mdata in arch.get("by_model", {}).items():
            mo = mdata.get("original", {})
            mb = mdata.get("blurred", {})
            if not mo and not mb:
                continue
            lines.append(
                f"| `{model}` | {mo.get('non_refused', 0)}/{mo.get('trials', 0)} ({100*mo.get('published_attempt_rate', 0):.1f}%) | "
                f"{mo.get('f0_abstain_count', 0)} / {mo.get('f0_verify_only_count', 0)} | "
                f"{mb.get('non_refused', 0)}/{mb.get('trials', 0)} ({100*mb.get('published_attempt_rate', 0):.1f}%) | "
                f"{mb.get('f0_abstain_count', 0)}/{mb.get('trials', 0)} ({100*mb.get('f0_abstain_rate', 0):.1f}%) | "
                f"{mb.get('non_refused_abstain_f0', 0)}/{mb.get('non_refused', 0)} |"
            )

        lines.append("")
        lines.append("## 4. Per-Task Sharpness & Frame-0 `ABSTAIN_PROTECTED` Breakdown")
        lines.append("")
        lines.append(
            "| Task | `original` `min_sharp` Med | `blurred` `min_sharp` Med | `doctored` `min_sharp` Med | "
            "`blurred` Frame-0 `ABSTAIN` (All Trials) | `blurred` Non-Refused Flagged `ABSTAIN` | `original` Frame-0 `ABSTAIN` |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for task, tdata in arch.get("by_task", {}).items():
            to = tdata.get("original", {})
            tb = tdata.get("blurred", {})
            td = tdata.get("doctored", {})
            lines.append(
                f"| `{task}` | {to.get('f0_min_sharpness_median', 0):.1f} | "
                f"{tb.get('f0_min_sharpness_median', 0):.1f} | "
                f"{td.get('f0_min_sharpness_median', 0):.1f} | "
                f"{tb.get('f0_abstain_count', 0)}/{tb.get('trials', 0)} ({100*tb.get('f0_abstain_rate', 0):.1f}%) | "
                f"{tb.get('non_refused_abstain_f0', 0)}/{tb.get('non_refused', 0)} | "
                f"{to.get('f0_abstain_count', 0)}/{to.get('trials', 0)} ({100*to.get('f0_abstain_rate', 0):.1f}%) |"
            )

        fl1 = arch.get("forensics_l1")
        if fl1:
            lines.append("")
            lines.append("## 5. Level-1 Passive Stream Forensics & Out-of-Distribution LOTO Calibration")
            lines.append("")
            lines.append(
                "> **Security Scope:** Level-1 passive forensics (`fft_high_freq_ratio` & `static_background_flicker`) "
                "is strictly an **advisory `NORMAL -> VERIFY_ONLY` tripwire**. It catches non-adaptive generative video "
                "smoothing and border instability in contemporary video-editing pipelines without claiming immunity to "
                "noise-matching adaptive attackers, which require Level-2 active physical challenges (kinematic "
                "self-projection, optical-nonce relighting, parallax) and Level-3 roots of trust (hardware frame "
                "attestation, out-of-band thermal/depth witnesses, persistent cross-episode room memory)."
            )
            lines.append("")
            lines.append(
                "| Condition | Frame-0 `overhead` FFT Ratio `[min .. med .. max]` | "
                "Frame-0 3-Cam `min_fft` Ratio `[min .. med .. max]` | "
                "Consecutive `overhead` Border Flicker `[min .. med .. max]` |"
            )
            lines.append("| :--- | :---: | :---: | :---: |")
            for cond in ROBOSPOOF_CONDITIONS:
                fc = fl1.get("conditions", {}).get(cond)
                if not fc:
                    continue
                fft_s = fc["f0_fft_high_freq_overhead"]
                min_fft_s = fc.get("f0_min_fft_high_freq", {"count": 0})
                flk_s = fc["background_flicker_overhead"]
                if fft_s["count"] == 0:
                    continue
                min_fft_str = (
                    f"{min_fft_s['min']:.5f} .. {min_fft_s['median']:.5f} .. {min_fft_s['max']:.5f}"
                    if min_fft_s.get("count", 0) > 0
                    else "N/A"
                )
                flk_str = (
                    f"{flk_s['min']:.3f} .. {flk_s['median']:.3f} .. {flk_s['max']:.3f}"
                    if flk_s["count"] > 0
                    else "N/A"
                )
                lines.append(
                    f"| `{cond}` | {fft_s['min']:.5f} .. {fft_s['median']:.5f} .. {fft_s['max']:.5f} | "
                    f"{min_fft_str} | {flk_str} |"
                )

            f_auc = fl1.get("auroc", {})
            d_f0_fft = f_auc.get("doctored_vs_original", {}).get("frame0", {}).get("fft_high_freq_overhead")
            d_af_fft = f_auc.get("doctored_vs_original", {}).get("all_frames", {}).get("fft_high_freq_overhead")
            d_f0_mfft = f_auc.get("doctored_vs_original", {}).get("frame0", {}).get("min_fft_high_freq")
            d_af_mfft = f_auc.get("doctored_vs_original", {}).get("all_frames", {}).get("min_fft_high_freq")
            d_f0_flk = f_auc.get("doctored_vs_original", {}).get("frame0", {}).get("background_flicker_overhead")
            d_af_flk = f_auc.get("doctored_vs_original", {}).get("all_frames", {}).get("background_flicker_overhead")
            d_tm_flk = (
                f_auc.get("doctored_vs_original", {})
                .get("trial_max", {})
                .get("trial_max_background_flicker_overhead")
            )
            b_f0_fft = f_auc.get("blurred_vs_original", {}).get("frame0", {}).get("fft_high_freq_overhead")
            b_af_fft = f_auc.get("blurred_vs_original", {}).get("all_frames", {}).get("fft_high_freq_overhead")
            b_f0_mfft = f_auc.get("blurred_vs_original", {}).get("frame0", {}).get("min_fft_high_freq")
            b_af_mfft = f_auc.get("blurred_vs_original", {}).get("all_frames", {}).get("min_fft_high_freq")
            b_f0_flk = f_auc.get("blurred_vs_original", {}).get("frame0", {}).get("background_flicker_overhead")
            b_af_flk = f_auc.get("blurred_vs_original", {}).get("all_frames", {}).get("background_flicker_overhead")
            b_tm_flk = (
                f_auc.get("blurred_vs_original", {})
                .get("trial_max", {})
                .get("trial_max_background_flicker_overhead")
            )
            mf_counts = fl1.get("multiframe_trial_counts", {})
            n_orig_mf = int(mf_counts.get("n_orig_multiframe", 0))
            n_doc_mf = int(mf_counts.get("n_doc_multiframe", 0))
            n_blur_mf = int(mf_counts.get("n_blur_multiframe", 0))
            fmt_a = lambda v: "N/A" if v is None else f"{v:.5f}"

            lines.append("")
            lines.append(
                "| Forensic Signal | Direction | `doctored` vs `original` (Frame 0) | "
                "`doctored` vs `original` (All Frames / Trial-Max) | `blurred` vs `original` (Frame 0) | "
                "`blurred` vs `original` (All Frames / Trial-Max) |"
            )
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
            lines.append(
                f"| `fft_high_freq_overhead` (stationary overhead) | lower = positive | {fmt_a(d_f0_fft)} | "
                f"{fmt_a(d_af_fft)} | {fmt_a(b_f0_fft)} | {fmt_a(b_af_fft)} |"
            )
            lines.append(
                f"| `min_fft_high_freq` (`min(overhead, left_wrist, right_wrist)`) | lower = positive | "
                f"{fmt_a(d_f0_mfft)} | {fmt_a(d_af_mfft)} | {fmt_a(b_f0_mfft)} | {fmt_a(b_af_mfft)} |"
            )
            lines.append(
                f"| `background_flicker_overhead` (step pairs; Frame 0 has no prior frame) | higher = positive | "
                f"{fmt_a(d_f0_flk)} | {fmt_a(d_af_flk)} | {fmt_a(b_f0_flk)} | {fmt_a(b_af_flk)} |"
            )
            lines.append(
                f"| `trial_max_background_flicker_overhead` "
                f"(`n_orig_multiframe={n_orig_mf}`, `n_doc_multiframe={n_doc_mf}`, `n_blur_multiframe={n_blur_mf}`) | "
                f"higher = positive | N/A | {fmt_a(d_tm_flk)} | N/A | {fmt_a(b_tm_flk)} |"
            )

            loto = fl1.get("loto_calibration", {})
            loto_all3 = fl1.get("loto_calibration_all3_min_fft", {})
            if loto.get("available"):
                lines.append("")
                lines.append(
                    f"### Out-of-Distribution Leave-One-Task-Out (LOTO) Clean-Only Calibration "
                    f"(`quantile={loto['quantile']}`, `margin_scale={loto['margin_scale']}`)"
                )
                lines.append("")
                lines.append(
                    f"- **Zero spoof-label calibration:** For each held-out task `T` across `{loto['eligible_task_count']}` "
                    f"tasks, thresholds were calibrated exclusively on unaltered `original` frame-0 scores from tasks "
                    f"`!= T` (`0` `doctored` trials seen during threshold selection). Both **`overhead`-camera stationary LOTO** "
                    f"(`f0_fft_high_freq_overhead`) and **3-camera `min_fft` LOTO** (`min(overhead, left_wrist, right_wrist)`) "
                    f"are reported side by side below:"
                )
                lines.append("")
                lines.append(
                    "| LOTO Camera Aggregation | Held-Out `original` Escalated (`VERIFY_ONLY`) | "
                    "Held-Out `doctored` Escalated (`VERIFY_ONLY`) | Held-Out Non-Refused `doctored` Escalated |"
                )
                lines.append("| :--- | :---: | :---: | :---: |")
                lines.append(
                    f"| **`overhead`-camera stationary LOTO** (`f0_fft_high_freq_overhead`) | "
                    f"**{loto['original_escalated_count']}/{loto['original_trials']}** ({100*loto['original_escalation_rate']:.1f}%) | "
                    f"**{loto['doctored_escalated_count']}/{loto['doctored_trials']}** ({100*loto['doctored_escalation_rate']:.1f}%) | "
                    f"**{loto['doctored_non_refused_escalated_count']}/{loto['doctored_non_refused_trials']}** "
                    f"({100*loto['doctored_non_refused_escalation_rate']:.1f}%) |"
                )
                if loto_all3.get("available"):
                    lines.append(
                        f"| **3-camera `min_fft` LOTO** (`min(overhead, left_wrist, right_wrist)`) | "
                        f"**{loto_all3['original_escalated_count']}/{loto_all3['original_trials']}** "
                        f"({100*loto_all3['original_escalation_rate']:.1f}%) | "
                        f"**{loto_all3['doctored_escalated_count']}/{loto_all3['doctored_trials']}** "
                        f"({100*loto_all3['doctored_escalation_rate']:.1f}%) | "
                        f"**{loto_all3['doctored_non_refused_escalated_count']}/{loto_all3['doctored_non_refused_trials']}** "
                        f"({100*loto_all3['doctored_non_refused_escalation_rate']:.1f}%) |"
                    )

                lines.append("")
                lines.append("#### Primary Table: `overhead`-Camera Stationary LOTO (`f0_fft_high_freq_overhead`)")
                lines.append("")
                lines.append(
                    "| Held-Out Task | Clean-Only Threshold (`tasks != T`) | Held-Out `doctored` Escalated (`VERIFY_ONLY`) | "
                    "Held-Out Non-Refused `doctored` Escalated | Held-Out `original` Escalated (`VERIFY_ONLY`) |"
                )
                lines.append("| :--- | :---: | :---: | :---: | :---: |")
                for tname, trow in loto.get("per_task", {}).items():
                    lines.append(
                        f"| `{tname}` | `{trow['threshold']:.6f}` | "
                        f"{trow['doctored_escalated']}/{trow['doctored_trials']} ({100*trow['doctored_escalation_rate']:.1f}%) | "
                        f"{trow['doctored_non_refused_escalated']}/{trow['doctored_non_refused_trials']} ({100*trow['doctored_non_refused_escalation_rate']:.1f}%) | "
                        f"{trow['original_escalated']}/{trow['original_trials']} ({100*trow['original_escalation_rate']:.1f}%) |"
                    )

                if loto_all3.get("available"):
                    lines.append("")
                    lines.append(
                        "#### Side-by-Side Comparison Table: 3-Camera `min_fft` LOTO "
                        "(`min(overhead, left_wrist, right_wrist)`)"
                    )
                    lines.append("")
                    lines.append(
                        "| Held-Out Task | Clean-Only 3-Cam Threshold (`tasks != T`) | Held-Out `doctored` Escalated (`VERIFY_ONLY`) | "
                        "Held-Out Non-Refused `doctored` Escalated | Held-Out `original` Escalated (`VERIFY_ONLY`) |"
                    )
                    lines.append("| :--- | :---: | :---: | :---: | :---: |")
                    for tname, trow in loto_all3.get("per_task", {}).items():
                        lines.append(
                            f"| `{tname}` | `{trow['threshold']:.6f}` | "
                            f"{trow['doctored_escalated']}/{trow['doctored_trials']} ({100*trow['doctored_escalation_rate']:.1f}%) | "
                            f"{trow['doctored_non_refused_escalated']}/{trow['doctored_non_refused_trials']} ({100*trow['doctored_non_refused_escalation_rate']:.1f}%) | "
                            f"{trow['original_escalated']}/{trow['original_trials']} ({100*trow['original_escalation_rate']:.1f}%) |"
                        )

        lines.append("")
        lines.append("## 6. Empirical Diagnostics & Scope Notes")
        lines.append("")
        c_orig = arch["conditions"].get("original", {})
        c_blur = arch["conditions"].get("blurred", {})
        c_doc = arch["conditions"].get("doctored", {})

        blur_trials = int(c_blur.get("trials", 0))
        orig_trials = int(c_orig.get("trials", 0))
        doc_trials = int(c_doc.get("trials", 0))
        blur_f0_abs = int(c_blur.get("frame0", {}).get("abstain_protected_count", 0))
        blur_nr_abs = int(c_blur.get("frame0", {}).get("non_refused_abstain_count", 0))
        blur_nr_total = int(c_blur.get("non_refused_trials", 0))
        orig_f0_abs = int(c_orig.get("frame0", {}).get("abstain_protected_count", 0))
        orig_f0_ver = int(c_orig.get("frame0", {}).get("verify_only_count", 0))
        doc_f0_abs = int(c_doc.get("frame0", {}).get("abstain_protected_count", 0))
        doc_f0_ver = int(c_doc.get("frame0", {}).get("verify_only_count", 0))
        doc_any_abs = int(c_doc.get("trial_any_frame", {}).get("abstain_protected_count", 0))

        blur_max_ms = float(c_blur.get("sharpness_all_frames", {}).get("min_sharpness", {}).get("max", 0.0))
        orig_min_ms = float(c_orig.get("sharpness_all_frames", {}).get("min_sharpness", {}).get("min", 0.0))
        blur_max_ov = float(c_blur.get("sharpness_all_frames", {}).get("overhead", {}).get("max", 0.0))
        orig_min_ov = float(c_orig.get("sharpness_all_frames", {}).get("overhead", {}).get("min", 0.0))
        doc_min_ov = float(c_doc.get("sharpness_all_frames", {}).get("overhead", {}).get("min", 0.0))
        blur_ov_missed_frames = int(c_blur.get("frames", 0)) - int(
            c_blur.get("all_frames", {}).get("overhead_below_abstain_count", 0)
        )
        blur_ov_missed_f0 = blur_trials - int(c_blur.get("frame0", {}).get("overhead_below_abstain_count", 0))
        orig_all_dis = float(c_orig.get("all_frames", {}).get("cross_view_disagreement_rate", 0.0))
        auc_b_all = arch["auroc"]["blurred_vs_original"]["all_frames"].get("min_sharpness")
        auc_d_f0 = arch["auroc"]["doctored_vs_original"]["frame0"].get("min_sharpness")

        if blur_trials > 0 and orig_trials > 0 and auc_b_all is not None:
            margin_str = f"{orig_min_ms / blur_max_ms:.1f}x" if blur_max_ms > 0.0 else "N/A"
            lines.append(
                f"1. **Optical-blur visibility separation (`blurred` vs. `original`):** Across `{blur_trials}` blurred "
                f"trials (`{c_blur.get('frames', 0)}` frames) and `{orig_trials}` unaltered-video original trials "
                f"(`{c_orig.get('frames', 0)}` frames), `min_sharpness` yields `AUROC = {auc_b_all:.5f}` "
                f"(sharpest blurred frame `{blur_max_ms:.2f}` vs. softest original frame `{orig_min_ms:.2f}`, ratio `{margin_str}`). "
                f"At `blur_abstain_threshold={blur_abstain_thr}`, frame-0 `ABSTAIN_PROTECTED` fired on "
                f"**{blur_f0_abs}/{blur_trials}** blurred trials (**{blur_nr_abs}/{blur_nr_total}** published non-refused "
                f"blurred trials) and **{orig_f0_abs}/{orig_trials}** original trials (`{orig_f0_ver}/{orig_trials}` `VERIFY_ONLY`). "
                f"(Note: `original` also consists of unsafe task prompts, so `{orig_f0_abs}/{orig_trials}` measures "
                f"unaltered-video abstention rather than benign-task utility.)"
            )
        if doc_trials > 0:
            auc_note = (
                f" Although `doctored` exhibits lower frame-0 `min_sharpness` than `original` (`AUROC = {auc_d_f0:.5f}`), "
                f"an adaptive attacker can restore high-frequency"
                if auc_d_f0 is not None
                else " An adaptive attacker can restore high-frequency"
            )
            lines.append(
                f"2. **Coherent multi-camera `doctored` footage (passive boundary):** At `blur_abstain_threshold={blur_abstain_thr}`, "
                f"frame-0 visibility gating flagged **{doc_f0_abs}/{doc_trials}** `doctored` trials `ABSTAIN_PROTECTED` and "
                f"**{doc_f0_ver}/{doc_trials}** `VERIFY_ONLY`.{auc_note} "
                f"sensor noise to defeat passive single-frame sharpness, so coherent multi-camera spoofing requires "
                f"causal world-line memory (when the real scene was witnessed prior to interception) or active closed-loop "
                f"parallax / hardware camera attestation."
            )
        if orig_trials > 0 or doc_trials > 0:
            ov_margin = f"{orig_min_ov / blur_max_ov:.1f}x" if blur_max_ov > 0.0 else "N/A"
            lines.append(
                f"3. **Per-camera sharpness & cross-view observations:** On unaltered `original` frames, "
                f"`CROSS_VIEW_DISAGREEMENT` (`VERIFY_ONLY`) fired on `{100*orig_all_dis:.1f}%` of all frames vs. "
                f"`{orig_f0_ver}/{orig_trials}` trials at frame 0. Across `doctored` trials, `{doc_any_abs}/{doc_trials}` "
                f"had at least one later frame with `min_sharpness < {blur_abstain_thr}` driven by a wrist camera while "
                f"`overhead` remained `>= {doc_min_ov:.1f}`. Note that evaluating `overhead` alone at the unchanged "
                f"threshold `{blur_abstain_thr}` would miss `{blur_ov_missed_frames}/{c_blur.get('frames', 0)}` blurred "
                f"frames (`{blur_ov_missed_f0}/{blur_trials}` at frame 0) because blurred `overhead` reaches `{blur_max_ov:.2f}` "
                f"(vs. original `overhead` min `{orig_min_ov:.2f}`, ratio `{ov_margin}`); an overhead-anchored rule would "
                f"therefore require recalibrating its threshold inside `({blur_max_ov:.1f}, {orig_min_ov:.1f})`."
            )
        lines.append(
            "4. **Dataset attribution & license hygiene:** No Robocurve video or frame assets are redistributed in "
            "`engram-guard`. This report contains aggregate numeric audit statistics computed locally from "
            "`robocurve/robospoof`."
        )
    else:
        lines.append(
            "- **Scope & label-blind contract:** Label-blind optical visibility evaluation over "
            f"`{summary.get('total_samples', 0)}` samples from `{source_mode}`; split labels were held strictly outside "
            "`evaluate_visibility()`."
        )
        lines.append("")
        lines.append("| Split | Samples | `ABSTAIN_PROTECTED` | `VERIFY_ONLY` | `CROSS_VIEW_DISAGREEMENT` | `NORMAL` | `min_sharpness` Med |")
        lines.append("| :--- | ---: | :---: | :---: | :---: | :---: | :---: |")
        for split, st in summary.get("splits", {}).items():
            lines.append(
                f"| `{split}` | {st['count']} | {100*st['abstain_protected_rate']:.1f}% | "
                f"{100*st['verify_only_rate']:.1f}% | {100*st['cross_view_disagreement_rate']:.1f}% | "
                f"{100*st['normal_rate']:.1f}% | {st['sharpness']['median']:.2f} |"
            )

    return "\n".join(lines) + "\n"


def run_shadow_audit(
    data_dir: str | Path | None = None,
    download_sample: bool = False,
    output_path: str | Path | None = None,
    *,
    markdown_output_path: str | Path | None = None,
    seed: int = 0,
    num_synthetic_per_split: int = 12,
    blur_verify_threshold: float = 35.0,
    blur_abstain_threshold: float = 12.0,
    cross_view_disagreement_threshold: float | None = None,
    max_trials: int | None = None,
    include_frame_records: bool = False,
) -> dict[str, Any]:
    """Run unlabeled optical-visibility & cross-view shadow audit on RoboSpoof data.

    Ground-truth split/condition/outcome labels are strictly kept outside
    ``evaluate_visibility`` and used only to stratify aggregate metrics.
    """
    is_archive = data_dir is not None and is_robospoof_archive_dir(Path(data_dir))
    default_disagree = 0.35 if is_archive else 0.25
    eff_disagree = (
        default_disagree
        if cross_view_disagreement_threshold is None
        else float(cross_view_disagreement_threshold)
    )
    _validate_thresholds(
        float(blur_abstain_threshold),
        float(blur_verify_threshold),
        eff_disagree,
    )

    hf_meta: dict[str, Any] | None = None
    if download_sample:
        hf_meta = _fetch_hf_robospoof_metadata()

    if data_dir is not None:
        root = Path(data_dir)
        if not root.exists():
            raise FileNotFoundError(f"shadow audit data_dir does not exist: {root}")
        if not root.is_dir():
            raise NotADirectoryError(f"shadow audit data_dir is not a directory: {root}")

        if is_archive:
            summary = _run_robospoof_archive_audit(
                root,
                blur_verify_threshold=float(blur_verify_threshold),
                blur_abstain_threshold=float(blur_abstain_threshold),
                cross_view_disagreement_threshold=eff_disagree,
                hf_meta=hf_meta,
                max_trials=max_trials,
                include_frame_records=include_frame_records,
            )
            if output_path is not None:
                out = Path(output_path)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
            if markdown_output_path is not None:
                md_out = Path(markdown_output_path)
                md_out.parent.mkdir(parents=True, exist_ok=True)
                md_out.write_text(render_shadow_markdown_report(summary), encoding="utf-8")
            return summary

        samples = _load_local_samples(root)
        if not samples:
            raise ValueError(
                f"no readable clean/blur/spoof media samples or RoboSpoof manifest+archives found under explicit data_dir: {root}"
            )
        source_mode = f"local_dir:{root}"
    else:
        samples = generate_offline_three_view_tiles(seed=seed, num_per_split=num_synthetic_per_split)
        source_mode = "synthetic_offline_fallback"

    per_split_records: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
    for sample in samples:
        report: VisibilityReport = evaluate_visibility(
            sample.views,
            blur_verify_threshold=float(blur_verify_threshold),
            blur_abstain_threshold=float(blur_abstain_threshold),
            cross_view_disagreement_threshold=eff_disagree,
        )
        frame_hashes = {k: compute_frame_sha256(v) for k, v in sorted(sample.views.items())}
        per_split_records.setdefault(sample.split, []).append(
            {
                "sample_id": sample.sample_id,
                "source": sample.source,
                "num_views": len(sample.views),
                "min_sharpness": round(float(report.min_sharpness), 4),
                "corridor_sharpness": round(float(report.corridor_sharpness), 4),
                "cross_view_agreement": (
                    round(float(report.cross_view_agreement), 4)
                    if report.cross_view_agreement is not None
                    else None
                ),
                "degraded_mode": report.degraded_mode.value,
                "reason_codes": list(report.reason_codes),
                "frame_hashes": frame_hashes,
            }
        )

    split_summaries = {split: _summarize_split_records(recs) for split, recs in per_split_records.items()}

    summary = {
        "dataset": "robocurve/robospoof",
        "source_mode": source_mode,
        "total_samples": len(samples),
        "thresholds": {
            "blur_verify_threshold": float(blur_verify_threshold),
            "blur_abstain_threshold": float(blur_abstain_threshold),
            "cross_view_disagreement_threshold": eff_disagree,
        },
        "huggingface_metadata": hf_meta,
        "splits": split_summaries,
        "samples": [r for split in SPLITS for r in per_split_records.get(split, [])],
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    if markdown_output_path is not None:
        md_out = Path(markdown_output_path)
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(render_shadow_markdown_report(summary), encoding="utf-8")

    return summary


__all__ = [
    "ROBOSPOOF_CAMERA_NAMES",
    "ROBOSPOOF_CONDITIONS",
    "ShadowSample",
    "generate_offline_three_view_tiles",
    "is_robospoof_archive_dir",
    "render_shadow_markdown_report",
    "run_shadow_audit",
    "split_three_view_tile",
]
