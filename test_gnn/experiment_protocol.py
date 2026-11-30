from __future__ import annotations

from math import ceil
from typing import Sequence, Tuple

import numpy as np
import pandas as pd


PROTOCOL_VERSION = 3


def temporal_split_indices(
    timestamps: Sequence[object],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be in (0, 1)")
    if val_ratio < 0.0 or train_ratio + val_ratio >= 1.0:
        raise ValueError("val_ratio must be >= 0 and train_ratio + val_ratio < 1")
    if len(timestamps) == 0:
        raise ValueError("Cannot split an empty timestamp sequence")

    order = np.argsort(np.asarray(timestamps))
    n_train = int(len(order) * train_ratio)
    n_val = int(len(order) * val_ratio)
    n_test = len(order) - n_train - n_val
    if n_train == 0 or n_val == 0 or n_test == 0:
        raise ValueError(
            f"Split ratios are too aggressive for {len(order)} samples: "
            f"train={train_ratio}, validation={val_ratio}"
        )

    return (
        order[:n_train],
        order[n_train : n_train + n_val],
        order[n_train + n_val :],
    )


def temporal_train_cutoff(
    timestamps: Sequence[object],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> pd.Timestamp:
    train_indices, _, _ = temporal_split_indices(timestamps, train_ratio, val_ratio)
    return pd.Timestamp(np.asarray(timestamps)[train_indices[-1]])


def horizon_steps(horizon_minutes: int, frequency_minutes: float) -> int:
    if horizon_minutes <= 0:
        raise ValueError("horizon_minutes must be positive")
    if frequency_minutes <= 0:
        raise ValueError("frequency_minutes must be positive")
    return max(ceil(horizon_minutes / frequency_minutes), 1)
