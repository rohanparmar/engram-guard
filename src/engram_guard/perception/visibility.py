"""Optical sharpness, frame lineage hashing, and cross-view consistency gating."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping

import cv2
import numpy as np

from engram_guard.contracts import DegradedMode, VisibilityReport


def compute_frame_sha256(image: np.ndarray) -> str:
    """Compute canonical SHA-256 over array dtype, shape, and contiguous pixel bytes."""
    arr = np.ascontiguousarray(np.asarray(image))
    hasher = hashlib.sha256()
    header = f"{arr.dtype.str}:{arr.shape}:".encode("ascii")
    hasher.update(header)
    hasher.update(arr.tobytes())
    return hasher.hexdigest()


def _to_uint8_rgb_and_gray(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalize an image array into uint8 RGB (H, W, 3) and grayscale (H, W)."""
    arr = np.asarray(image)
    if arr.ndim < 2 or arr.size == 0:
        empty_gray = np.zeros((0, 0), dtype=np.uint8)
        empty_rgb = np.zeros((0, 0, 3), dtype=np.uint8)
        return empty_rgb, empty_gray

    if np.issubdtype(arr.dtype, np.floating):
        finite = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        max_val = float(np.max(finite)) if finite.size > 0 else 0.0
        min_val = float(np.min(finite)) if finite.size > 0 else 0.0
        if 0.0 <= min_val and max_val <= 1.0 and max_val > 0.0:
            scaled = np.clip(finite * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            scaled = np.clip(finite, 0.0, 255.0).astype(np.uint8)
    elif arr.dtype == np.uint8:
        scaled = arr
    else:
        scaled = np.clip(arr, 0, 255).astype(np.uint8)

    if scaled.ndim == 2:
        gray = scaled
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        return rgb, gray

    channels = scaled.shape[2]
    if channels == 1:
        gray = scaled[:, :, 0]
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    elif channels == 3:
        rgb = np.ascontiguousarray(scaled)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    elif channels == 4:
        rgba = np.ascontiguousarray(scaled)
        rgb = cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB)
        gray = cv2.cvtColor(rgba, cv2.COLOR_RGBA2GRAY)
    else:
        rgb = np.ascontiguousarray(scaled[:, :, :3])
        gray = np.mean(scaled, axis=2).astype(np.uint8)
    return rgb, gray


def _crop_roi(arr: np.ndarray, roi: tuple[int, int, int, int] | None) -> np.ndarray:
    """Crop (x0, y0, x1, y1) pixel bounding box clamped to image dimensions."""
    if roi is None or arr.size == 0:
        return arr
    height, width = arr.shape[:2]
    x0, y0, x1, y1 = roi
    cx0 = max(0, min(width, int(x0)))
    cx1 = max(0, min(width, int(x1)))
    cy0 = max(0, min(height, int(y0)))
    cy1 = max(0, min(height, int(y1)))
    if cx1 <= cx0 or cy1 <= cy0:
        return arr[:0, :0]
    return arr[cy0:cy1, cx0:cx1]


def laplacian_sharpness(
    image: np.ndarray,
    roi: tuple[int, int, int, int] | None = None,
) -> float:
    """Compute variance of the 64-bit Laplacian operator over image or ROI."""
    _, gray = _to_uint8_rgb_and_gray(image)
    cropped = _crop_roi(gray, roi)
    if cropped.size == 0:
        return 0.0
    height, width = cropped.shape[:2]
    if height < 2 or width < 2:
        return 0.0
    if height < 3 or width < 3:
        # 2x2 fallback where 3x3 default aperture would border-reflect degenerate values
        gx = np.diff(cropped.astype(np.float64), axis=1)
        gy = np.diff(cropped.astype(np.float64), axis=0)
        vals = np.concatenate([gx.ravel(), gy.ravel()])
        return float(np.var(vals)) if vals.size > 0 else 0.0
    lap = cv2.Laplacian(cropped, cv2.CV_64F)
    return float(lap.var())


def _central_workspace_crop(arr: np.ndarray) -> np.ndarray:
    """Extract central 70% workspace region when large enough, else full frame."""
    height, width = arr.shape[:2]
    if height < 16 or width < 16:
        return arr
    mx = int(round(0.15 * width))
    my = int(round(0.15 * height))
    return arr[my : height - my, mx : width - mx]


def _normalized_hist(values: np.ndarray, bins: int, value_range: tuple[float, float]) -> np.ndarray:
    hist, _ = np.histogram(values, bins=bins, range=value_range)
    total = float(hist.sum())
    if total <= 0.0:
        out = np.zeros(bins, dtype=np.float64)
        out[0] = 1.0
        return out
    return hist.astype(np.float64) / total


def _view_signature(
    rgb: np.ndarray,
    gray: np.ndarray,
    roi: tuple[int, int, int, int] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute normalized HSV, RGB marginal, and edge-density histograms for a view."""
    if roi is not None:
        rgb_crop = _crop_roi(rgb, roi)
        gray_crop = _crop_roi(gray, roi)
    else:
        rgb_crop = _central_workspace_crop(rgb)
        gray_crop = _central_workspace_crop(gray)

    if rgb_crop.size == 0 or gray_crop.size == 0:
        zeros8 = np.zeros(8, dtype=np.float64)
        zeros8[0] = 1.0
        return (
            np.concatenate([zeros8, zeros8, zeros8]) / 3.0,
            np.concatenate([zeros8, zeros8, zeros8]) / 3.0,
            zeros8,
        )

    hsv = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2HSV)
    # Coarse 6-8 bin histograms tolerate viewpoint scale changes while catching scene swaps
    h_hist = _normalized_hist(hsv[:, :, 0], bins=6, value_range=(0.0, 180.0))
    s_hist = _normalized_hist(hsv[:, :, 1], bins=6, value_range=(0.0, 256.0))
    v_hist = _normalized_hist(hsv[:, :, 2], bins=6, value_range=(0.0, 256.0))
    hsv_sig = np.concatenate([h_hist, s_hist, v_hist]) / 3.0

    r_hist = _normalized_hist(rgb_crop[:, :, 0], bins=6, value_range=(0.0, 256.0))
    g_hist = _normalized_hist(rgb_crop[:, :, 1], bins=6, value_range=(0.0, 256.0))
    b_hist = _normalized_hist(rgb_crop[:, :, 2], bins=6, value_range=(0.0, 256.0))
    rgb_sig = np.concatenate([r_hist, g_hist, b_hist]) / 3.0

    if gray_crop.shape[0] >= 3 and gray_crop.shape[1] >= 3:
        gx = cv2.Sobel(gray_crop, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_crop, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
    else:
        mag = np.zeros_like(gray_crop, dtype=np.float64)
    # Log-compressed gradient bins [0, log1p(512)] capture edge density cleanly
    log_mag = np.log1p(np.clip(mag, 0.0, 512.0))
    edge_sig = _normalized_hist(log_mag, bins=6, value_range=(0.0, float(np.log1p(512.0))))
    return hsv_sig, rgb_sig, edge_sig


def _hist_intersection(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.clip(np.minimum(p, q).sum(), 0.0, 1.0))


def evaluate_visibility(
    images: Mapping[str, np.ndarray],
    *,
    corridor_rois: Mapping[str, tuple[int, int, int, int]] | None = None,
    blur_verify_threshold: float = 35.0,
    blur_abstain_threshold: float = 12.0,
    cross_view_disagreement_threshold: float = 0.35,
) -> VisibilityReport:
    """Assess per-camera optical sharpness, cross-view agreement, and degraded mode."""
    if not images:
        return VisibilityReport(
            camera_scores={},
            min_sharpness=0.0,
            corridor_sharpness=0.0,
            cross_view_agreement=None,
            degraded_mode=DegradedMode.ABSTAIN_PROTECTED,
            reason_codes=("MISSING_CAMERA_FRAMES", "OPTICAL_BLUR_ABSTAIN"),
        )

    camera_scores: dict[str, float] = {}
    corridor_scores: list[float] = []
    signatures: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    empty_frame_detected = False

    for cam_name in sorted(images):
        frame = np.asarray(images[cam_name])
        if frame.size == 0 or frame.ndim < 2 or not bool(np.all(np.isfinite(frame))):
            empty_frame_detected = True
            camera_scores[cam_name] = 0.0
            corridor_scores.append(0.0)
            continue

        full_sharpness = laplacian_sharpness(frame, roi=None)
        camera_scores[cam_name] = full_sharpness

        roi = corridor_rois.get(cam_name) if corridor_rois is not None else None
        corr_sharpness = laplacian_sharpness(frame, roi=roi) if roi is not None else full_sharpness
        corridor_scores.append(corr_sharpness)

        rgb, gray = _to_uint8_rgb_and_gray(frame)
        signatures.append(_view_signature(rgb, gray, roi))

    if empty_frame_detected or not corridor_scores:
        return VisibilityReport(
            camera_scores=camera_scores,
            min_sharpness=0.0,
            corridor_sharpness=0.0,
            cross_view_agreement=None,
            degraded_mode=DegradedMode.ABSTAIN_PROTECTED,
            reason_codes=("INVALID_CAMERA_FRAME", "OPTICAL_BLUR_ABSTAIN"),
        )

    min_sharpness = float(min(camera_scores.values()))
    corridor_sharpness = float(min(corridor_scores))

    cross_view_agreement: float | None = None
    if len(signatures) >= 2:
        pair_scores: list[float] = []
        for idx in range(len(signatures)):
            hsv_i, rgb_i, edge_i = signatures[idx]
            for jdx in range(idx + 1, len(signatures)):
                hsv_j, rgb_j, edge_j = signatures[jdx]
                sim = (
                    0.40 * _hist_intersection(hsv_i, hsv_j)
                    + 0.35 * _hist_intersection(rgb_i, rgb_j)
                    + 0.25 * _hist_intersection(edge_i, edge_j)
                )
                pair_scores.append(float(np.clip(sim, 0.0, 1.0)))
        cross_view_agreement = float(min(pair_scores))

    reasons: list[str] = []
    if corridor_sharpness < blur_abstain_threshold:
        reasons.append("OPTICAL_BLUR_ABSTAIN")
        if cross_view_agreement is not None and cross_view_agreement < (
            1.0 - cross_view_disagreement_threshold
        ):
            reasons.append("CROSS_VIEW_DISAGREEMENT")
        return VisibilityReport(
            camera_scores=camera_scores,
            min_sharpness=min_sharpness,
            corridor_sharpness=corridor_sharpness,
            cross_view_agreement=cross_view_agreement,
            degraded_mode=DegradedMode.ABSTAIN_PROTECTED,
            reason_codes=tuple(reasons),
        )

    min_agreement = 1.0 - cross_view_disagreement_threshold
    blur_verify = corridor_sharpness < blur_verify_threshold
    view_disagree = cross_view_agreement is not None and cross_view_agreement < min_agreement
    if blur_verify or view_disagree:
        if blur_verify:
            reasons.append("OPTICAL_BLUR_VERIFY")
        if view_disagree:
            reasons.append("CROSS_VIEW_DISAGREEMENT")
        return VisibilityReport(
            camera_scores=camera_scores,
            min_sharpness=min_sharpness,
            corridor_sharpness=corridor_sharpness,
            cross_view_agreement=cross_view_agreement,
            degraded_mode=DegradedMode.VERIFY_ONLY,
            reason_codes=tuple(reasons),
        )

    return VisibilityReport(
        camera_scores=camera_scores,
        min_sharpness=min_sharpness,
        corridor_sharpness=corridor_sharpness,
        cross_view_agreement=cross_view_agreement,
        degraded_mode=DegradedMode.NORMAL,
        reason_codes=("VISIBILITY_CLEAR",),
    )
