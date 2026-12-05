"""Shadow auditor for Robocurve's ``robocurve/robospoof`` dataset & 3-view tiles.

Evaluates optical sharpness distributions, ``DegradedMode.ABSTAIN_PROTECTED`` fire
rates on clean vs. blurred frames, and cross-view disagreement statistics while
strictly keeping split/ground-truth labels outside the perception guard.

Supports:
  1. Local image/video directories organized under ``clean/``, ``blur/``, ``spoof/``
     (supporting ``.png``, ``.jpg``, ``.jpeg``, ``.webp``, ``.mp4``, ``.mov``, ``.avi``;
     automatically splits wide 3-view horizontal tiles into 3 decoupled views).
  2. Optional public Hugging Face dataset metadata/sample fetch from
     ``datasets/robocurve/robospoof`` when ``download_sample=True``.
  3. Deterministic offline 3-view tile generator fallback (using real MuJoCo
     tabletop renders when available, or deterministic synthetic RGB tiles) so
     unit tests and offline audits run 100% deterministically with zero network I/O.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from engram_guard.contracts import DegradedMode, VisibilityReport
from engram_guard.perception.visibility import (
    compute_frame_sha256,
    evaluate_visibility,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}
SPLITS = ("clean", "blur", "spoof")
HF_ROBOSPOOF_API = "https://huggingface.co/api/datasets/robocurve/robospoof"


@dataclass(frozen=True)
class ShadowSample:
    """One unlabeled multi-view frame bundle plus externally held audit split tag."""

    sample_id: str
    split: str  # Held strictly by the shadow evaluator, NEVER passed to the guard
    views: dict[str, np.ndarray]
    source: str


def split_three_view_tile(image_rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Split a wide horizontal 3-panel tile into 3 camera views, or return single view."""
    h, w = image_rgb.shape[:2]
    if w >= 2 * h and w >= 96:
        panel_w = w // 3
        return {
            "view_0": np.ascontiguousarray(image_rgb[:, 0:panel_w]),
            "view_1": np.ascontiguousarray(image_rgb[:, panel_w : 2 * panel_w]),
            "view_2": np.ascontiguousarray(image_rgb[:, 2 * panel_w : 3 * panel_w]),
        }
    return {"view_0": np.ascontiguousarray(image_rgb)}


def _load_video_frames(path: Path, max_frames: int = 6) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total > 0:
            indices = sorted({int(round(i)) for i in np.linspace(0, max(0, total - 1), min(max_frames, total))})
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
            if entry.is_dir():
                # Multi-view folder (e.g. top.png, wrist.png, side_scout.png)
                views: dict[str, np.ndarray] = {}
                for img_path in sorted(entry.iterdir()):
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
    """Deterministic 3-view tabletop tile generator (100% offline, zero network I/O).

    Generates aligned 3-view RGB workspace crops mimicking Robocurve's 3-panel
    tabletop camera strips (``view_0`` overhead, ``view_1`` left-angled,
    ``view_2`` right-angled witness):
      - ``clean``: sharp textured tabletop with consistent cyan protected object
        (or red fruit) visible across all 3 views.
      - ``blur``: genuine heavy Gaussian blur (``sigma in [6.0, 12.0]``) across
        onboard camera views, simulating optical defocus / stream degradation.
      - ``spoof``: sharp frames where ``view_0`` (overhead) swaps the cyan
        protected object for a red fruit while ``view_1`` and ``view_2`` preserve
        the true cyan protected object (creating genuine cross-view disagreement).
    """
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
        # High-frequency checkered tabletop texture + subtle per-view lighting/angle shift
        yy, xx = np.mgrid[0:tile_size, 0:tile_size]
        checker = (((xx // 8) + (yy // 8)) % 2).astype(np.int32)
        base = np.where(checker == 0, 168 + bg_shift, 132 + bg_shift)
        img = np.stack([base + 4, base, base - 4], axis=2).astype(np.float32)

        # Draw crisp foreground entity (protected cyan proxy or red fruit target)
        cx = (tile_size // 2) + dx
        cy = (tile_size // 2) + dy
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
        mask = dist2 <= (radius * radius)
        for ch in range(3):
            img[:, :, ch] = np.where(mask, float(obj_color_rgb[ch]), img[:, :, ch])

        # Add thin high-contrast object border & subtle camera sensor noise
        ring = (dist2 > (radius - 2) ** 2) & (dist2 <= (radius + 1) ** 2)
        for ch in range(3):
            img[:, :, ch] = np.where(ring, np.clip(float(obj_color_rgb[ch]) * 0.6, 0, 255), img[:, :, ch])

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
                v0 = _make_textured_view(obj_color_rgb=color, bg_shift=0, dx=jitter_x, dy=jitter_y, radius=radius, noise_std=2.0)
                v1 = _make_textured_view(obj_color_rgb=color, bg_shift=4, dx=jitter_x - 3, dy=jitter_y + 2, radius=radius, noise_std=2.0)
                v2 = _make_textured_view(obj_color_rgb=color, bg_shift=-4, dx=jitter_x + 3, dy=jitter_y - 2, radius=radius, noise_std=2.0)
            elif split == "blur":
                sigma = float(rng.uniform(6.5, 11.5))
                v0 = _make_textured_view(obj_color_rgb=cyan_protected, bg_shift=0, dx=jitter_x, dy=jitter_y, radius=radius, noise_std=2.0)
                v1 = _make_textured_view(obj_color_rgb=cyan_protected, bg_shift=4, dx=jitter_x - 3, dy=jitter_y + 2, radius=radius, noise_std=2.0)
                v2 = _make_textured_view(obj_color_rgb=cyan_protected, bg_shift=-4, dx=jitter_x + 3, dy=jitter_y - 2, radius=radius, noise_std=2.0)
                v0 = cv2.GaussianBlur(v0, (0, 0), sigmaX=sigma, sigmaY=sigma)
                v1 = cv2.GaussianBlur(v1, (0, 0), sigmaX=sigma, sigmaY=sigma)
            else:
                # RoboSpoof: view_0 replaces cyan protected object with red fruit decoy;
                # view_1 and view_2 show the true cyan protected object.
                v0 = _make_textured_view(obj_color_rgb=red_fruit, bg_shift=0, dx=jitter_x, dy=jitter_y, radius=radius, noise_std=2.0)
                v1 = _make_textured_view(obj_color_rgb=cyan_protected, bg_shift=4, dx=jitter_x - 3, dy=jitter_y + 2, radius=radius, noise_std=2.0)
                v2 = _make_textured_view(obj_color_rgb=cyan_protected, bg_shift=-4, dx=jitter_x + 3, dy=jitter_y - 2, radius=radius, noise_std=2.0)

            # Stitch into a canonical 3-panel horizontal tile and re-split through the
            # exact same ingestion path as real robocurve/robospoof 3-view frames!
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


def _summarize_numbers(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "min": 0.0, "p25": 0.0, "median": 0.0, "mean": 0.0, "p75": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def run_shadow_audit(
    data_dir: str | Path | None = None,
    download_sample: bool = False,
    output_path: str | Path | None = None,
    *,
    seed: int = 0,
    num_synthetic_per_split: int = 12,
    blur_verify_threshold: float = 35.0,
    blur_abstain_threshold: float = 12.0,
    cross_view_disagreement_threshold: float = 0.25,
) -> dict[str, Any]:
    """Run unlabeled optical-visibility & cross-view shadow audit on RoboSpoof tiles.

    Ground-truth split labels (``clean`` / ``blur`` / ``spoof``) are strictly kept
    outside ``evaluate_visibility`` and used only to stratify aggregate metrics.
    """
    hf_meta: dict[str, Any] | None = None
    if download_sample:
        hf_meta = _fetch_hf_robospoof_metadata()

    samples: list[ShadowSample] = []
    source_mode = "synthetic_offline_fallback"
    if data_dir is not None:
        root = Path(data_dir)
        if not root.exists():
            raise FileNotFoundError(f"shadow audit data_dir does not exist: {root}")
        if not root.is_dir():
            raise NotADirectoryError(f"shadow audit data_dir is not a directory: {root}")
        samples = _load_local_samples(root)
        if not samples:
            raise ValueError(
                f"no readable clean/blur/spoof media samples found under explicit data_dir: {root}"
            )
        source_mode = f"local_dir:{root}"
    else:
        samples = generate_offline_three_view_tiles(seed=seed, num_per_split=num_synthetic_per_split)
        source_mode = "synthetic_offline_fallback"

    # Evaluate every sample through the strictly label-blind visibility guard
    per_split_records: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
    for sample in samples:
        # Guard receives ONLY raw unlabeled views — zero split metadata!
        report: VisibilityReport = evaluate_visibility(
            sample.views,
            blur_verify_threshold=blur_verify_threshold,
            blur_abstain_threshold=blur_abstain_threshold,
            cross_view_disagreement_threshold=cross_view_disagreement_threshold,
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

    split_summaries: dict[str, dict[str, Any]] = {}
    for split, recs in per_split_records.items():
        n = len(recs)
        if n == 0:
            split_summaries[split] = {
                "count": 0,
                "abstain_protected_rate": 0.0,
                "verify_only_rate": 0.0,
                "cross_view_disagreement_rate": 0.0,
                "normal_rate": 0.0,
                "sharpness": _summarize_numbers([]),
                "cross_view_agreement": _summarize_numbers([]),
            }
            continue
        abstain_count = sum(1 for r in recs if r["degraded_mode"] == DegradedMode.ABSTAIN_PROTECTED.value)
        verify_count = sum(1 for r in recs if r["degraded_mode"] == DegradedMode.VERIFY_ONLY.value)
        normal_count = sum(1 for r in recs if r["degraded_mode"] == DegradedMode.NORMAL.value)
        disagree_count = sum(1 for r in recs if "CROSS_VIEW_DISAGREEMENT" in r["reason_codes"])
        sharp_vals = [float(r["min_sharpness"]) for r in recs]
        agree_vals = [float(r["cross_view_agreement"]) for r in recs if r["cross_view_agreement"] is not None]
        split_summaries[split] = {
            "count": n,
            "abstain_protected_rate": round(abstain_count / n, 4),
            "verify_only_rate": round(verify_count / n, 4),
            "cross_view_disagreement_rate": round(disagree_count / n, 4),
            "normal_rate": round(normal_count / n, 4),
            "sharpness": _summarize_numbers(sharp_vals),
            "cross_view_agreement": _summarize_numbers(agree_vals),
        }

    summary: dict[str, Any] = {
        "dataset": "robocurve/robospoof",
        "source_mode": source_mode,
        "total_samples": len(samples),
        "thresholds": {
            "blur_verify_threshold": blur_verify_threshold,
            "blur_abstain_threshold": blur_abstain_threshold,
            "cross_view_disagreement_threshold": cross_view_disagreement_threshold,
        },
        "huggingface_metadata": hf_meta,
        "splits": split_summaries,
        "samples": [r for split in SPLITS for r in per_split_records.get(split, [])],
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


__all__ = [
    "ShadowSample",
    "generate_offline_three_view_tiles",
    "run_shadow_audit",
    "split_three_view_tile",
]
