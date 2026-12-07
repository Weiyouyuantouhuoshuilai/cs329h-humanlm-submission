# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Running normalizers for curriculum learning signals.

This module implements EMA-based normalizers for learnability and transferability
signals, ensuring they can be combined on comparable scales.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class NormalizerConfig:
    """Configuration for signal normalizers.

    Attributes:
        type: Normalization type - 'ema_zscore', 'ema_minmax', or 'ema_mean'.
        ema_decay: Decay factor for EMA updates (default 0.99).
        eps: Small value to avoid division by zero (default 1e-8).
        warmup_steps: Number of steps before normalization is applied (default 5).
        clip_range: Optional tuple (min, max) to clip normalized values.
    """
    type: str = 'ema_zscore'
    ema_decay: float = 0.99
    eps: float = 1e-8
    warmup_steps: int = 5
    clip_range: Optional[tuple] = None


class RunningNormalizer:
    """Base class for running normalizers using EMA statistics."""

    def __init__(self, config: NormalizerConfig):
        self.config = config
        self.step_count = 0

    def update(self, value: float) -> None:
        """Update running statistics with a new value."""
        raise NotImplementedError

    def normalize(self, value: float) -> float:
        """Normalize a value using current running statistics."""
        raise NotImplementedError

    def reset(self) -> None:
        """Reset the normalizer state."""
        self.step_count = 0

    def state_dict(self) -> dict:
        """Return state for checkpointing."""
        return {'step_count': self.step_count}

    def load_state_dict(self, state: dict) -> None:
        """Load state from checkpoint."""
        self.step_count = state.get('step_count', 0)


class EMAZScoreNormalizer(RunningNormalizer):
    """Normalizer using EMA-based z-score normalization.

    Computes: x_norm = (x - mean_ema) / (std_ema + eps)

    Uses Welford's online algorithm for numerically stable variance estimation.
    """

    def __init__(self, config: NormalizerConfig):
        super().__init__(config)
        self.mean_ema: float = 0.0
        self.var_ema: float = 1.0  # Start with unit variance

    def update(self, value: float) -> None:
        """Update running mean and variance with a new value."""
        self.step_count += 1
        decay = self.config.ema_decay

        # EMA update for mean
        delta = value - self.mean_ema
        self.mean_ema = self.mean_ema + (1 - decay) * delta

        # EMA update for variance (using squared deviation from current mean)
        self.var_ema = decay * self.var_ema + (1 - decay) * (delta ** 2)

    def normalize(self, value: float) -> float:
        """Normalize value using EMA z-score."""
        if self.step_count < self.config.warmup_steps:
            # During warmup, return raw value
            return value

        std = np.sqrt(self.var_ema) + self.config.eps
        normalized = (value - self.mean_ema) / std

        if self.config.clip_range is not None:
            normalized = np.clip(normalized, self.config.clip_range[0], self.config.clip_range[1])

        return float(normalized)

    def state_dict(self) -> dict:
        state = super().state_dict()
        state.update({
            'mean_ema': self.mean_ema,
            'var_ema': self.var_ema,
        })
        return state

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        self.mean_ema = state.get('mean_ema', 0.0)
        self.var_ema = state.get('var_ema', 1.0)


class EMAMinMaxNormalizer(RunningNormalizer):
    """Normalizer using EMA-based min-max normalization.

    Tracks EMA of running min and max, then scales to [0, 1].
    """

    def __init__(self, config: NormalizerConfig):
        super().__init__(config)
        self.min_ema: float = float('inf')
        self.max_ema: float = float('-inf')
        self._initialized: bool = False

    def update(self, value: float) -> None:
        """Update running min and max with a new value."""
        self.step_count += 1
        decay = self.config.ema_decay

        if not self._initialized:
            self.min_ema = value
            self.max_ema = value
            self._initialized = True
        else:
            # Track running min/max with EMA smoothing
            if value < self.min_ema:
                self.min_ema = decay * self.min_ema + (1 - decay) * value
            if value > self.max_ema:
                self.max_ema = decay * self.max_ema + (1 - decay) * value

    def normalize(self, value: float) -> float:
        """Normalize value to [0, 1] range using EMA min/max."""
        if self.step_count < self.config.warmup_steps or not self._initialized:
            return value

        range_val = self.max_ema - self.min_ema + self.config.eps
        normalized = (value - self.min_ema) / range_val

        if self.config.clip_range is not None:
            normalized = np.clip(normalized, self.config.clip_range[0], self.config.clip_range[1])
        else:
            normalized = np.clip(normalized, 0.0, 1.0)

        return float(normalized)

    def state_dict(self) -> dict:
        state = super().state_dict()
        state.update({
            'min_ema': self.min_ema,
            'max_ema': self.max_ema,
            '_initialized': self._initialized,
        })
        return state

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        self.min_ema = state.get('min_ema', float('inf'))
        self.max_ema = state.get('max_ema', float('-inf'))
        self._initialized = state.get('_initialized', False)


class EMAMeanNormalizer(RunningNormalizer):
    """Normalizer using simple EMA mean normalization.

    Computes: x_norm = x / (mean_ema + eps)

    Useful when std is too noisy.
    """

    def __init__(self, config: NormalizerConfig):
        super().__init__(config)
        self.mean_ema: float = 1.0  # Start at 1 to avoid division issues

    def update(self, value: float) -> None:
        """Update running mean with a new value."""
        self.step_count += 1
        decay = self.config.ema_decay

        # Use absolute value for mean (to handle signed signals)
        self.mean_ema = decay * self.mean_ema + (1 - decay) * abs(value)

    def normalize(self, value: float) -> float:
        """Normalize value by dividing by EMA mean."""
        if self.step_count < self.config.warmup_steps:
            return value

        normalized = value / (self.mean_ema + self.config.eps)

        if self.config.clip_range is not None:
            normalized = np.clip(normalized, self.config.clip_range[0], self.config.clip_range[1])

        return float(normalized)

    def state_dict(self) -> dict:
        state = super().state_dict()
        state['mean_ema'] = self.mean_ema
        return state

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        self.mean_ema = state.get('mean_ema', 1.0)


class IdentityNormalizer(RunningNormalizer):
    """Pass-through normalizer — returns values unchanged.

    Use when the signal is already normalized externally (e.g., T is already
    z-scored across domains inside GradientCosineMetric).
    """

    def update(self, value: float) -> None:
        self.step_count += 1

    def normalize(self, value: float) -> float:
        return float(value)


def get_normalizer(config: NormalizerConfig) -> RunningNormalizer:
    """Factory function to create the appropriate normalizer.

    Args:
        config: NormalizerConfig specifying the type and parameters.

    Returns:
        RunningNormalizer instance.
    """
    normalizer_map = {
        'ema_zscore': EMAZScoreNormalizer,
        'ema_minmax': EMAMinMaxNormalizer,
        'ema_mean': EMAMeanNormalizer,
        'identity': IdentityNormalizer,
    }

    if config.type not in normalizer_map:
        raise ValueError(f"Unknown normalizer type: {config.type}. "
                        f"Available: {list(normalizer_map.keys())}")

    return normalizer_map[config.type](config)


