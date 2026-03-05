from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy.signal import resample_poly


def to_2d_channels(signal: np.ndarray) -> np.ndarray:
    signal_array = np.asarray(signal)
    if signal_array.ndim == 1:
        return signal_array[:, None]
    return signal_array


def cast_to_original_dtype(signal: np.ndarray, original_dtype: np.dtype) -> np.ndarray:
    signal_float = np.asarray(signal, dtype=np.float64)
    if np.issubdtype(original_dtype, np.integer):
        dtype_info = np.iinfo(original_dtype)
        signal_float = np.rint(signal_float)
        signal_float = np.clip(signal_float, dtype_info.min, dtype_info.max)
    return signal_float.astype(original_dtype)


def get_peak_and_clip_bounds(signal: np.ndarray, dtype: np.dtype) -> tuple[float, float, float]:
    signal_float = np.asarray(signal, dtype=np.float64)
    if np.issubdtype(dtype, np.integer):
        dtype_info = np.iinfo(dtype)
        peak_amplitude = float(max(abs(dtype_info.min), abs(dtype_info.max)))
        clip_min, clip_max = float(dtype_info.min), float(dtype_info.max)
    elif np.issubdtype(dtype, np.floating):
        peak_amplitude = float(np.max(np.abs(signal_float)))
        if peak_amplitude == 0:
            peak_amplitude = 1.0
        clip_min, clip_max = -peak_amplitude, peak_amplitude
    else:
        raise TypeError("Unsupported WAV data type")
    return peak_amplitude, clip_min, clip_max


def maybe_resample_for_noise_threshold(
    signal: np.ndarray,
    source_sample_rate: int,
    threshold_frequency_hz: float,
    allow_resample: bool,
) -> tuple[np.ndarray, int, bool]:
    nyquist = source_sample_rate / 2.0
    if threshold_frequency_hz <= 0 or threshold_frequency_hz <= nyquist:
        return np.asarray(signal), int(source_sample_rate), False
    if not allow_resample:
        raise ValueError(
            f"Threshold {threshold_frequency_hz:.2f}Hz exceeds Nyquist {nyquist:.2f}Hz; resample confirmation required"
        )

    target_sample_rate = int(math.ceil(threshold_frequency_hz * 2.2))
    gcd_value = math.gcd(target_sample_rate, int(source_sample_rate))
    up_factor = int(target_sample_rate // gcd_value)
    down_factor = int(source_sample_rate // gcd_value)
    signal_2d = to_2d_channels(np.asarray(signal, dtype=np.float64))
    resampled = np.vstack(
        [resample_poly(signal_2d[:, idx], up_factor, down_factor) for idx in range(signal_2d.shape[1])]
    ).T
    return resampled, target_sample_rate, True


def match_length(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    reference_1d = np.asarray(reference).reshape(-1)
    candidate_1d = np.asarray(candidate).reshape(-1)
    if candidate_1d.size == reference_1d.size:
        return candidate_1d
    if candidate_1d.size > reference_1d.size:
        return candidate_1d[: reference_1d.size]

    padded = np.zeros(reference_1d.size, dtype=candidate_1d.dtype)
    padded[: candidate_1d.size] = candidate_1d
    return padded


def target_sample_rate_for_duration(num_samples: int, target_seconds: float) -> int:
    if target_seconds <= 0:
        raise ValueError("target_seconds must be positive")
    return max(1, int(round(num_samples / target_seconds)))


def resample_1d_signal(signal: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if target_rate <= 0 or source_rate <= 0:
        raise ValueError("sample rates must be positive")
    gcd_value = math.gcd(int(target_rate), int(source_rate))
    up_factor = int(target_rate // gcd_value)
    down_factor = int(source_rate // gcd_value)
    return resample_poly(np.asarray(signal, dtype=np.float64), up_factor, down_factor)
