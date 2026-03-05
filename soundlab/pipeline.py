from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .analysis import plot_fft_comparison, plot_full_fft_comparison, plot_residue
from .io import read_wav, write_oscilloscope_csv, write_simple_csv, write_wav
from .noise import add_noise
from .reconstruct import reconstruct_to_reference_duration
from .transforms import cast_to_original_dtype, maybe_resample_for_noise_threshold, to_2d_channels

# Type for progress callbacks: (stage_label, current_step, total_steps)
ProgressCallback = Callable[[str, int, int], None]


@dataclass
class ProcessingConfig:
    noise_level: float = 5.0
    threshold_frequency_hz: float = 115000.0
    noise_frequency_hz: float | None = None
    allow_resample: bool = False
    reconstruct: bool = True
    csv_time_column: str = "in s"
    csv_voltage_column: str = "C2 in V"
    simple_csv_column: str = "amplitude"


@dataclass
class ProcessingResult:
    warning_requires_resample_confirmation: bool = False
    warning_message: str | None = None
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _count_steps(n_channels: int, reconstruct: bool) -> int:
    """Pre-calculate total pipeline steps for progress reporting."""
    # 1 read + 7 per channel + 1 transmitted wav
    total = 1 + 7 * n_channels + 1
    if reconstruct:
        # n_channels reconstruct + 1 write
        total += n_channels + 1
    return total


def process_wav_file(
    wav_path: Path,
    output_dir: Path,
    config: ProcessingConfig,
    reference_wav_path: Path | None = None,
    progress: ProgressCallback | None = None,
) -> ProcessingResult:
    output_dir.mkdir(parents=True, exist_ok=True)

    def _report(label: str, step: int, total: int) -> None:
        if progress is not None:
            progress(label, step, total)

    _report("Reading WAV file", 0, 1)
    wav_data = read_wav(wav_path)
    original = to_2d_channels(wav_data.data)
    original_dtype = original.dtype
    working_sample_rate = int(wav_data.sample_rate)
    working_signal = original.astype(np.float64)

    if (
        config.noise_frequency_hz is not None
        and config.threshold_frequency_hz > 0
        and config.noise_frequency_hz > config.threshold_frequency_hz
        and not config.allow_resample
    ):
        return ProcessingResult(
            warning_requires_resample_confirmation=True,
            warning_message=(
                f"Noise frequency {config.noise_frequency_hz:.2f}Hz exceeds threshold "
                f"{config.threshold_frequency_hz:.2f}Hz. Enable resampling to continue."
            ),
        )

    resampled = False
    if config.threshold_frequency_hz > (working_sample_rate / 2.0):
        if not config.allow_resample:
            return ProcessingResult(
                warning_requires_resample_confirmation=True,
                warning_message=(
                    f"Threshold {config.threshold_frequency_hz:.2f}Hz exceeds Nyquist "
                    f"{working_sample_rate / 2.0:.2f}Hz. Enable resampling to continue."
                ),
            )
        working_signal, working_sample_rate, resampled = maybe_resample_for_noise_threshold(
            working_signal,
            source_sample_rate=working_sample_rate,
            threshold_frequency_hz=config.threshold_frequency_hz,
            allow_resample=True,
        )

    n_channels = working_signal.shape[1]
    total_steps = _count_steps(n_channels, config.reconstruct)
    step = 1  # step 0 was "Reading WAV"
    _report("Reading WAV file", step, total_steps)

    artifacts: list[dict[str, Any]] = []
    noisy_channels: list[np.ndarray] = []
    for channel_idx in range(n_channels):
        channel = working_signal[:, channel_idx]
        ch_label = f"Ch {channel_idx}"

        _report(f"{ch_label}: writing clean CSV", step, total_steps)
        clean_csv = output_dir / f"{wav_path.stem}_clean_ch{channel_idx}.csv"
        write_simple_csv(channel, clean_csv, config.simple_csv_column)
        artifacts.append({"name": clean_csv.name, "path": clean_csv, "kind": "csv"})
        step += 1

        _report(f"{ch_label}: injecting noise", step, total_steps)
        noisy_channel = add_noise(
            channel.astype(np.float64),
            noise_level=config.noise_level,
            sample_rate=working_sample_rate,
            noise_frequency_hz=config.noise_frequency_hz,
            threshold_frequency_hz=config.threshold_frequency_hz,
        ).astype(np.float64)
        noisy_channels.append(noisy_channel)
        step += 1

        _report(f"{ch_label}: writing noisy CSV", step, total_steps)
        noisy_csv = output_dir / f"{wav_path.stem}_noisy_ch{channel_idx}.csv"
        write_simple_csv(noisy_channel, noisy_csv, config.simple_csv_column)
        artifacts.append({"name": noisy_csv.name, "path": noisy_csv, "kind": "csv"})
        step += 1

        _report(f"{ch_label}: oscilloscope CSV", step, total_steps)
        osc_csv = output_dir / f"{wav_path.stem}_osc_ch{channel_idx}.csv"
        write_oscilloscope_csv(
            noisy_channel,
            sample_rate=working_sample_rate,
            output_path=osc_csv,
            voltage_column=config.csv_voltage_column,
            time_column=config.csv_time_column,
        )
        artifacts.append({"name": osc_csv.name, "path": osc_csv, "kind": "csv"})
        step += 1

        _report(f"{ch_label}: FFT comparison plot", step, total_steps)
        fft_plot = output_dir / f"{wav_path.stem}_fft_ch{channel_idx}.png"
        plot_fft_comparison(
            original_signal=channel,
            noisy_signal=noisy_channel,
            sample_rate=working_sample_rate,
            threshold_frequency_hz=config.threshold_frequency_hz,
            output_path=fft_plot,
            title_prefix=f"Channel {channel_idx}",
        )
        artifacts.append({"name": fft_plot.name, "path": fft_plot, "kind": "plot"})
        step += 1

        _report(f"{ch_label}: residue plot", step, total_steps)
        residue_plot = output_dir / f"{wav_path.stem}_residue_ch{channel_idx}.png"
        plot_residue(
            residue_signal=noisy_channel - channel,
            sample_rate=working_sample_rate,
            output_path=residue_plot,
            title_prefix=f"Channel {channel_idx}",
        )
        artifacts.append({"name": residue_plot.name, "path": residue_plot, "kind": "plot"})
        step += 1

        _report(f"{ch_label}: full FFT plot", step, total_steps)
        full_fft_plot = output_dir / f"{wav_path.stem}_fft_full_ch{channel_idx}.png"
        plot_full_fft_comparison(
            original_signal=channel,
            synthesized_signal=noisy_channel,
            sample_rate=working_sample_rate,
            output_path=full_fft_plot,
            title_prefix=f"Channel {channel_idx}",
        )
        artifacts.append({"name": full_fft_plot.name, "path": full_fft_plot, "kind": "plot"})
        step += 1

    _report("Writing transmitted WAV", step, total_steps)
    noisy_stack = np.column_stack(noisy_channels)
    transmitted_wav = output_dir / f"{wav_path.stem}_transmitted.wav"
    transmitted_cast = cast_to_original_dtype(noisy_stack, original_dtype)
    if transmitted_cast.shape[1] == 1:
        write_wav(transmitted_wav, working_sample_rate, transmitted_cast[:, 0])
    else:
        write_wav(transmitted_wav, working_sample_rate, transmitted_cast)
    artifacts.append({"name": transmitted_wav.name, "path": transmitted_wav, "kind": "wav"})
    step += 1

    reconstructed_rate = working_sample_rate
    if config.reconstruct:
        if reference_wav_path:
            reference_wav = read_wav(reference_wav_path)
            reference_duration = reference_wav.data.shape[0] / float(reference_wav.sample_rate)
        else:
            reference_duration = original.shape[0] / float(wav_data.sample_rate)

        reconstructed_channels = []
        for idx in range(noisy_stack.shape[1]):
            _report(f"Reconstructing ch {idx}", step, total_steps)
            reconstructed_signal, reconstructed_rate = reconstruct_to_reference_duration(
                noisy_stack[:, idx],
                reference_duration_seconds=reference_duration,
            )
            reconstructed_channels.append(reconstructed_signal)
            step += 1

        _report("Writing reconstructed WAV", step, total_steps)
        reconstructed_stack = np.column_stack(reconstructed_channels)
        reconstructed_cast = cast_to_original_dtype(reconstructed_stack, original_dtype)
        reconstructed_wav = output_dir / f"{wav_path.stem}_reconstructed.wav"
        if reconstructed_cast.shape[1] == 1:
            write_wav(reconstructed_wav, reconstructed_rate, reconstructed_cast[:, 0])
        else:
            write_wav(reconstructed_wav, reconstructed_rate, reconstructed_cast)
        artifacts.append({"name": reconstructed_wav.name, "path": reconstructed_wav, "kind": "wav"})
        step += 1

    metadata = {
        "original_sample_rate": wav_data.sample_rate,
        "working_sample_rate": working_sample_rate,
        "channels": int(working_signal.shape[1]),
        "samples": int(working_signal.shape[0]),
        "resampled": resampled,
        "reconstructed_sample_rate": reconstructed_rate,
    }
    return ProcessingResult(artifacts=artifacts, metadata=metadata)
