from __future__ import annotations

from pathlib import Path
from typing import Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

FFT_FIGSIZE = (14, 8)
RESIDUE_FIGSIZE = (12, 5)
PLOT_DPI = 150


def plot_fft_comparison(
    original_signal: np.ndarray,
    noisy_signal: np.ndarray,
    sample_rate: Union[int, float],
    threshold_frequency_hz: float,
    output_path: Path,
    title_prefix: str,
) -> None:
    original_1d = np.asarray(original_signal, dtype=np.float64).reshape(-1)
    noisy_1d = np.asarray(noisy_signal, dtype=np.float64).reshape(-1)
    freq_axis = np.fft.rfftfreq(original_1d.size, d=1.0 / float(sample_rate))
    original_fft = np.abs(np.fft.rfft(original_1d))
    noisy_fft = np.abs(np.fft.rfft(noisy_1d))

    low_mask = (freq_axis >= 0.0) & (freq_axis <= 20000.0)
    high_start_hz = float(threshold_frequency_hz)
    high_end_hz = high_start_hz + 30000.0
    high_mask = (freq_axis >= high_start_hz) & (freq_axis <= high_end_hz)

    fig, axes = plt.subplots(2, 2, figsize=FFT_FIGSIZE)
    axes[0, 0].plot(freq_axis[low_mask], original_fft[low_mask], color="tab:blue", alpha=0.8)
    axes[0, 0].set_title(f"{title_prefix} - Original FFT (0-20kHz)")
    axes[0, 1].plot(freq_axis[low_mask], noisy_fft[low_mask], color="tab:orange", alpha=0.8)
    axes[0, 1].set_title(f"{title_prefix} - Noisy FFT (0-20kHz)")
    axes[1, 0].plot(freq_axis[high_mask], original_fft[high_mask], color="tab:green", alpha=0.8)
    axes[1, 0].set_title(f"{title_prefix} - Original FFT ({high_start_hz:.0f}-{high_end_hz:.0f}Hz)")
    axes[1, 1].plot(freq_axis[high_mask], noisy_fft[high_mask], color="tab:red", alpha=0.8)
    axes[1, 1].set_title(f"{title_prefix} - Noisy FFT ({high_start_hz:.0f}-{high_end_hz:.0f}Hz)")

    for row in axes:
        for ax in row:
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("Magnitude")

    fig.tight_layout()
    fig.savefig(output_path, dpi=PLOT_DPI)
    plt.close(fig)


def plot_residue(residue_signal: np.ndarray, sample_rate: Union[int, float], output_path: Path, title_prefix: str) -> None:
    residue_1d = np.asarray(residue_signal, dtype=np.float64).reshape(-1)
    time_axis = np.arange(residue_1d.size, dtype=np.float64) / float(sample_rate)
    fig, ax = plt.subplots(figsize=RESIDUE_FIGSIZE)
    ax.plot(time_axis, residue_1d, label="Residue", alpha=0.8)
    ax.set_title(f"{title_prefix} - Residue")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=PLOT_DPI)
    plt.close(fig)


def plot_full_fft_comparison(
    original_signal: np.ndarray,
    synthesized_signal: np.ndarray,
    sample_rate: Union[int, float],
    output_path: Path,
    title_prefix: str,
) -> None:
    original_1d = np.asarray(original_signal, dtype=np.float64).reshape(-1)
    synthesized_1d = np.asarray(synthesized_signal, dtype=np.float64).reshape(-1)
    min_len = min(original_1d.size, synthesized_1d.size)
    freq_axis = np.fft.rfftfreq(min_len, d=1.0 / float(sample_rate))
    original_fft = np.maximum(np.abs(np.fft.rfft(original_1d[:min_len])), 1e-12)
    synthesized_fft = np.maximum(np.abs(np.fft.rfft(synthesized_1d[:min_len])), 1e-12)

    fig, ax = plt.subplots(figsize=RESIDUE_FIGSIZE)
    ax.plot(freq_axis, original_fft, label="Reference FFT", alpha=0.8)
    ax.plot(freq_axis, synthesized_fft, label="Synth FFT", alpha=0.8)
    ax.set_title(f"{title_prefix} - Full FFT Spectrum")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=PLOT_DPI)
    plt.close(fig)
