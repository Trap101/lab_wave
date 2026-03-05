from __future__ import annotations

from pathlib import Path

import numpy as np

from soundlab.io import read_csv_channel, write_wav
from soundlab.transforms import target_sample_rate_for_duration


def csv_signal_to_wav(
    csv_path: Path,
    output_wav_path: Path,
    target_duration_seconds: float,
    value_column: str,
) -> int:
    signal = read_csv_channel(csv_path, preferred_column=value_column).astype(np.float64)
    target_sample_rate = target_sample_rate_for_duration(signal.size, target_duration_seconds)
    max_amplitude = np.max(np.abs(signal))
    normalized_signal = signal / max_amplitude if max_amplitude > 0 else signal
    audio_16bit = np.int16(np.clip(normalized_signal, -1.0, 1.0) * 32767)
    write_wav(output_wav_path, target_sample_rate, audio_16bit)
    return target_sample_rate


def main() -> None:
    csv_path = Path("input/C3/orig.csv")
    output_wav_path = Path("output.wav")
    sample_rate = csv_signal_to_wav(
        csv_path=csv_path,
        output_wav_path=output_wav_path,
        target_duration_seconds=7.0,
        value_column="C3 in V",
    )
    print(sample_rate)


if __name__ == "__main__":
    main()
