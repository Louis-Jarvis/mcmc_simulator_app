"""Sampler interface and owned batches of draws."""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class SampleBatch:
    draws: np.ndarray
    statistics: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        draws = np.array(self.draws, dtype=float, copy=True)
        if draws.ndim != 2 or not np.isfinite(draws).all():
            raise ValueError("Draws must be a finite two-dimensional array.")
        stats = {
            name: np.array(values, copy=True)
            for name, values in self.statistics.items()
        }
        if any(
            not isinstance(name, str)
            or not name
            or values.shape != (len(draws),)
            or values.dtype.kind not in "biuf"
            or not np.isfinite(values).all()
            for name, values in stats.items()
        ):
            raise ValueError("Statistics must have one finite numeric value per draw.")
        draws.setflags(write=False)
        for values in stats.values():
            values.setflags(write=False)
        object.__setattr__(self, "draws", draws)
        object.__setattr__(self, "statistics", stats)


class Sampler(Protocol):
    def advance(self, num_draws: int) -> SampleBatch:
        """Continue the chain by exactly num_draws transitions."""
        ...
