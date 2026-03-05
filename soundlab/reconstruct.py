from __future__ import annotations

import numpy as np

from .transforms import target_sample_rate_for_duration


def reconstruct_to_reference_duration(
    transmitted_signal: np.ndarray,
    reference_duration_seconds: float,
) -> tuple[np.ndarray, int]:
    transmitted_1d = np.asarray(transmitted_signal, dtype=np.float64).reshape(-1)
    target_sr = target_sample_rate_for_duration(transmitted_1d.size, reference_duration_seconds)
    return transmitted_1d, target_sr
