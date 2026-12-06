"""Advisory stream measurements in 8-bit pixel units. Calibration uses clean data only."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite

import cv2
import numpy as np
from numpy.typing import NDArray

from engram_guard.contracts import DegradedMode, ForensicReport
from engram_guard.perception.visibility import _to_uint8_rgb_and_gray


def _valid_frame(image: NDArray[np.generic]) -> bool:
    return (
        image.size > 0
        and (image.ndim == 2 or (image.ndim == 3 and image.shape[2] in (1, 3, 4)))
        and image.dtype.kind in "uif"
        and (image.dtype.kind != "f" or bool(np.isfinite(image).all()))
    )


def fft_high_freq_ratio(
    image: NDArray[np.generic], *, high_radius_frac: float = 0.25, dc_radius_px: float = 2.0
) -> float:
    """Fraction of non-DC L1 spectral amplitude above the specified radial frequency.

    Using L1 magnitude ``|F|`` rather than squared power ``|F|^2`` prevents low-frequency
    scene contrast from dominating high-frequency camera micro-texture across varied tabletops.
    """
    if not all(isfinite(v) and v >= 0 for v in (high_radius_frac, dc_radius_px)):
        raise ValueError("frequency radii must be finite and nonnegative")
    if not _valid_frame(image) or min(image.shape[:2]) < 3:
        return 0.0
    _, gray = _to_uint8_rgb_and_gray(image)
    h, w = gray.shape
    spectrum = np.fft.fftshift(np.fft.fft2(gray - gray.mean()))
    magnitude = np.abs(spectrum)
    y, x = np.ogrid[:h, :w]
    radius = np.hypot(y - h // 2, x - w // 2)
    retained = radius > dc_radius_px
    total = float(magnitude[retained].sum())
    if total == 0:
        return 0.0
    high = retained & (radius > high_radius_frac * min(h, w))
    return float(magnitude[high].sum() / total)


def static_background_flicker(
    prev_image: NDArray[np.generic], curr_image: NDArray[np.generic], *, border_frac: float = 0.20
) -> float:
    """Median per-pixel mean absolute RGB drift in a stationary camera's outer band."""
    if not 0 < border_frac <= 0.5:
        raise ValueError("border_frac must be in (0, 0.5]")
    if prev_image.shape != curr_image.shape or not all(map(_valid_frame, (prev_image, curr_image))):
        return 0.0
    prev, _ = _to_uint8_rgb_and_gray(prev_image)
    curr, _ = _to_uint8_rgb_and_gray(curr_image)
    drift = cv2.absdiff(curr, prev).mean(axis=2)
    h, w = drift.shape
    dy, dx = int(np.ceil(h * border_frac)), int(np.ceil(w * border_frac))
    border = np.ones((h, w), dtype=bool)
    border[dy : h - dy, dx : w - dx] = False
    return float(np.median(drift[border]))


def _normalized_residual(values: NDArray[np.float64]) -> NDArray[np.float64]:
    centered = values - values.mean()
    norm = float(np.linalg.norm(centered))
    return centered / norm if norm > 0 else np.zeros_like(centered)


def extract_prnu_residual(image: NDArray[np.generic], *, sigma: float = 1.5) -> NDArray[np.float64]:
    """Remove low-frequency luminance, center the residual and normalize its L2 energy."""
    if not isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    if not _valid_frame(image):
        return np.empty((0, 0), dtype=np.float64)
    _, gray = _to_uint8_rgb_and_gray(image)
    luminance = gray.astype(np.float64)
    return _normalized_residual(luminance - cv2.GaussianBlur(luminance, (0, 0), sigma))


def enroll_prnu_fingerprint(
    clean_frames: Sequence[NDArray[np.generic]], *, sigma: float = 1.5
) -> NDArray[np.float64]:
    """Enroll co-registered clean frames from one sensor. Each frame has equal weight."""
    if len(clean_frames) == 0:
        raise ValueError("enrollment requires at least one clean frame")
    total = extract_prnu_residual(clean_frames[0], sigma=sigma)
    if not total.size:
        raise ValueError("invalid enrollment frame")
    for frame in clean_frames[1:]:
        residual = extract_prnu_residual(frame, sigma=sigma)
        if residual.shape != total.shape:
            raise ValueError("enrollment frames must have the same valid image dimensions")
        total += residual
    return _normalized_residual(total / len(clean_frames))


def prnu_correlation(
    image: NDArray[np.generic], reference_fingerprint: NDArray[np.generic], *, sigma: float = 1.5
) -> float:
    """Cosine similarity with a spatially registered sensor fingerprint."""
    residual = extract_prnu_residual(image, sigma=sigma)
    if (
        not residual.size
        or residual.shape != reference_fingerprint.shape
        or not _valid_frame(reference_fingerprint)
    ):
        return 0.0
    reference = reference_fingerprint.astype(np.float64, copy=False)
    scale = float(np.max(np.abs(reference)))
    if scale == 0:
        return 0.0
    reference = reference / scale
    cosine = np.sum(residual * reference) / np.linalg.norm(reference)
    return float(np.clip(cosine, -1.0, 1.0))


def calibrate_clean_fft_threshold(
    clean_scores: Sequence[float], *, quantile: float = 0.01, margin_scale: float = 0.98
) -> float:
    """Estimate a lower-tail tripwire from a one-dimensional sample of clean scores."""
    scores = np.asarray(clean_scores, dtype=np.float64)
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("clean_scores must be a nonempty finite sequence")
    if not 0 < quantile < 1 or not isfinite(margin_scale) or margin_scale < 0:
        raise ValueError("require 0 < quantile < 1 and a finite nonnegative margin_scale")
    return float(np.quantile(scores, quantile) * margin_scale)


def evaluate_forensics(
    images: Mapping[str, NDArray[np.generic]],
    *,
    prev_images: Mapping[str, NDArray[np.generic]] | None = None,
    prnu_fingerprints: Mapping[str, NDArray[np.generic]] | None = None,
    fft_min_threshold: float | None = None,
    max_flicker_threshold: float = 4.5,
    min_prnu_correlation: float = 0.15,
    stationary_cameras: Sequence[str] | None = None,
) -> ForensicReport:
    """Measure every enabled signal and request verification on a threshold crossing."""
    if not all(
        isfinite(v)
        for v in (fft_min_threshold, max_flicker_threshold, min_prnu_correlation)
        if v is not None
    ):
        raise ValueError("forensic thresholds must be finite")
    fft = {cam: fft_high_freq_ratio(frame) for cam, frame in images.items()}
    flicker = {
        cam: static_background_flicker(prev_images[cam], frame)
        for cam, frame in images.items()
        if prev_images is not None
        and cam in prev_images
        and (stationary_cameras is None or cam in stationary_cameras)
    }
    correlations = {
        cam: prnu_correlation(frame, prnu_fingerprints[cam])
        for cam, frame in images.items()
        if prnu_fingerprints is not None and cam in prnu_fingerprints
    }
    min_fft = min(fft.values(), default=0.0)
    max_flicker = max(flicker.values(), default=None)
    min_correlation = min(correlations.values(), default=None)
    reasons: list[str] = []
    if fft_min_threshold is not None and min_fft < fft_min_threshold:
        reasons.append("SPECTRAL_ROLLOFF_ANOMALY")
    if max_flicker is not None and max_flicker > max_flicker_threshold:
        reasons.append("TEMPORAL_BACKGROUND_FLICKER")
    if min_correlation is not None and min_correlation < min_prnu_correlation:
        reasons.append("PRNU_FINGERPRINT_MISMATCH")
    return ForensicReport(
        fft_high_freq_scores=fft,
        min_fft_high_freq=min_fft,
        background_flicker_scores=flicker,
        max_background_flicker=max_flicker,
        prnu_correlations=correlations,
        min_prnu_correlation=min_correlation,
        escalate_to_verify=bool(reasons),
        degraded_mode=DegradedMode.VERIFY_ONLY if reasons else DegradedMode.NORMAL,
        reason_codes=tuple(reasons) or ("FORENSICS_CLEAR",),
    )
