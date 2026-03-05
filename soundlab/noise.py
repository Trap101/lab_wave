from __future__ import annotations

from typing import Union

import numpy as np

from .transforms import get_peak_and_clip_bounds


def add_noise(
    data: np.ndarray,
    noise_level: float,
    sample_rate: Union[int, float],
    noise_frequency_hz: Union[float, None],
    threshold_frequency_hz: float,
) -> np.ndarray:
    if noise_level < 0:
        raise ValueError("noise_level must be non-negative")
    if threshold_frequency_hz < 0:
        raise ValueError("threshold_frequency_hz must be non-negative")
    if noise_frequency_hz is not None and noise_frequency_hz < 0:
        raise ValueError("noise_frequency_hz must be non-negative")

    wav_array = np.asarray(data)
    original_dtype = wav_array.dtype
    wav_float = wav_array.astype(np.float64)
    peak_amplitude, clip_min, clip_max = get_peak_and_clip_bounds(wav_float, original_dtype)
    noise_std = peak_amplitude * (noise_level / 100.0)

    if noise_frequency_hz is None:
        noise = np.random.normal(0.0, noise_std, size=wav_float.shape)
    else:
        time_axis = np.arange(wav_float.shape[0], dtype=np.float64) / float(sample_rate)
        if wav_float.ndim == 1:
            phase = np.random.uniform(0.0, 2.0 * np.pi)
            noise = noise_std * np.sin(2.0 * np.pi * noise_frequency_hz * time_axis + phase)
        else:
            phases = np.random.uniform(0.0, 2.0 * np.pi, size=wav_float.shape[1])
            noise = noise_std * np.sin(2.0 * np.pi * noise_frequency_hz * time_axis[:, None] + phases[None, :])

    if threshold_frequency_hz > 0:
        freqs = np.fft.rfftfreq(wav_float.shape[0], d=1.0 / float(sample_rate))
        noise_spectrum = np.fft.rfft(noise, axis=0)
        noise_spectrum[freqs < threshold_frequency_hz] = 0
        noise = np.fft.irfft(noise_spectrum, n=wav_float.shape[0], axis=0)

    noisy_wav = np.clip(wav_float + noise, clip_min, clip_max)
    return noisy_wav.astype(original_dtype)
