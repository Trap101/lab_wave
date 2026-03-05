from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
from scipy.io import wavfile

CSV_VALUE_COLUMN_FALLBACK = "amplitude"
OSCILLOSCOPE_TIME_COLUMN = "in s"


@dataclass
class WavData:
    sample_rate: int
    data: np.ndarray


def read_wav(path: Union[str, Path]) -> WavData:
    sample_rate, data = wavfile.read(str(path))
    return WavData(sample_rate=int(sample_rate), data=np.asarray(data))


def write_wav(path: Union[str, Path], sample_rate: int, data: np.ndarray) -> None:
    wavfile.write(str(path), int(sample_rate), np.asarray(data))


def read_csv_channel(csv_path: Union[str, Path], preferred_column: str | None = None) -> np.ndarray:
    csv_data = pd.read_csv(csv_path)
    if preferred_column and preferred_column in csv_data.columns:
        return csv_data[preferred_column].to_numpy()
    if CSV_VALUE_COLUMN_FALLBACK in csv_data.columns:
        return csv_data[CSV_VALUE_COLUMN_FALLBACK].to_numpy()
    return csv_data.iloc[:, -1].to_numpy()


def write_simple_csv(signal: np.ndarray, output_path: Union[str, Path], value_column: str) -> None:
    pd.DataFrame({value_column: np.asarray(signal)}).to_csv(output_path, index=False)


def write_oscilloscope_csv(
    signal: np.ndarray,
    sample_rate: Union[int, float],
    output_path: Union[str, Path],
    voltage_column: str,
    time_column: str = OSCILLOSCOPE_TIME_COLUMN,
) -> None:
    signal_1d = np.asarray(signal, dtype=np.float64).reshape(-1)
    time_axis = np.arange(signal_1d.size, dtype=np.float64) / float(sample_rate)
    osc_df = pd.DataFrame({time_column: time_axis, voltage_column: signal_1d})
    osc_df.to_csv(output_path, index=False, float_format="%.8E")
