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
Priority functions for curriculum learning.

This module implements various priority/bandit strategies for determining
the sampling distribution of different data groups during training.

Extended with transfer-aware curriculum learning that combines:
- Learnability (R): How much the model can learn from a domain
- Transferability (T): How much learning from a domain helps other domains
"""

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from .masked import masked_mean
from .normalizer import NormalizerConfig, get_normalizer, RunningNormalizer
from .transfer_metrics import TransferConfig, get_transfer_metric, TransferMetricBase


def get_bandit_priority(*args, **kwargs):
    """Factory function to create the appropriate bandit priority instance.

    Args:
        type: Either 'joint', 'independent', or 'transfer_aware' bandit type.
        **kwargs: Additional arguments passed to the bandit constructor.

    Returns:
        BanditPriority instance.
    """
    assert 'type' in kwargs, 'type is required for initializing bandit priority'
    bandit_type = kwargs['type']
    if bandit_type == 'joint':
        return JointBandit(*args, **kwargs)
    elif bandit_type == 'independent':
        return IndependentBandit(*args, **kwargs)
    elif bandit_type == 'transfer_aware':
        return TransferAwareBandit(*args, **kwargs)
    else:
        raise ValueError(f'Invalid type: {bandit_type}. Available: joint, independent, transfer_aware')


class BasePriority:
    """Base class for priority functions used in curriculum learning."""

    def __init__(self, *args, **kwargs):
        pass

    def update(self, *args, **kwargs):
        pass

    def reset(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        raise NotImplementedError

    def get_metrics(self) -> dict[str, float]:
        """Return metrics for logging."""
        return {}


class DifficultyPriority(BasePriority):
    """Priority based on difficulty level (ascending order - easier first)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __call__(self, data: dict[str, Any]):
        return data['extra_info']['difficulty']


class ReverseDifficultyPriority(BasePriority):
    """Priority based on difficulty level (descending order - harder first)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __call__(self, data: dict[str, Any]):
        return -data['extra_info']['difficulty']


class BanditPriority(BasePriority):
    """Multi-armed bandit priority for curriculum learning.

    Uses advantage signals to update Q-values for different data groups,
    then samples from groups proportionally to their Q-values.

    Args:
        temperature: Temperature for Boltzmann sampling (higher = more uniform).
        lr: Learning rate for Q-value updates (exponential moving average).
        epsilon: Exploration rate for epsilon-greedy method.
        method: Sampling method - 'boltzmann', 'normalized_q', or 'greedy'.
        objective: What to use as reward - 'adv', 'unnormalized_adv', or 'progress'.
        feature: Feature(s) to group data by (e.g., ['difficulty'] or ['domain']).
                 Special feature 'domain' extracts domain from data_source field.
        dataset: The training dataset (required for initialization).
        initial_distribution: Initial Q-value distribution - 'uniform' (all zeros, equal per domain)
                             or 'proportional' (proportional to data counts per domain, like random sampling).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.temperature = kwargs.get('temperature', 1.0)
        self.learning_rate = kwargs.get('lr', 0.1)
        self.epsilon = kwargs.get('epsilon', 0.1)
        self.method = kwargs.get('method', 'boltzmann')
        self.objective = kwargs.get('objective', 'adv')
        self.feature = kwargs.get('feature', ['difficulty'])
        self.ucb_coef = float(kwargs.get('ucb_coef', 0.0))
        # Bandit-side mirror of the sampler's warmup_rounds.  When > 0, the
        # transfer-aware bandit skips normalizer / Q-value updates for the
        # first (warmup_rounds * num_arms) curriculum steps and instead just
        # caches raw R per arm.  After the gate lifts, the normalizer is
        # bulk-initialized from those cached observations.
        self.warmup_rounds = int(kwargs.get('warmup_rounds', 0))
        raw_init_dist = kwargs.get('initial_distribution', 'uniform')
        # "frequency" is an alias for "proportional" (probability ~ domain size).
        if raw_init_dist == 'frequency':
            raw_init_dist = 'proportional'
        self.initial_distribution = raw_init_dist  # 'uniform' or 'proportional'
        if self.initial_distribution not in ('uniform', 'proportional'):
            print(f"[BanditPriority] WARNING: Unknown initial_distribution={self.initial_distribution}, fallback to uniform")
            self.initial_distribution = 'uniform'

        if isinstance(self.feature, str):
            self.feature = [self.feature]

        # Check if we need domain extraction from data_source
        self.use_domain_feature = 'domain' in self.feature

        assert 'dataset' in kwargs, 'dataset is required for initializing bandit priority'

        self.init_bandit(kwargs['dataset'])

        # Initialize Q values based on distribution type
        if self.initial_distribution == 'proportional':
            # Set Q values proportional to data counts per arm
            arm_counts = np.array([len(self.arm_to_idx[arm]) for arm in range(self.num_arms)])
            # Normalize to have mean 0 (so initial probabilities are proportional but not too extreme)
            # Use log scale to reduce extreme differences
            if np.sum(arm_counts) > 0:
                # Normalize by total, then scale to reasonable range
                proportions = arm_counts / np.sum(arm_counts)
                # Use log to reduce extreme differences, then normalize to [-1, 1] range
                log_proportions = np.log(proportions + 1e-8)
                # Normalize to have mean 0 and reasonable scale
                self.q_values = (log_proportions - np.mean(log_proportions)) * 0.5
            else:
                self.q_values = np.zeros(self.num_arms)
            print(f"[BanditPriority] Initialized Q values proportionally to data counts: {dict(zip([self.arm_to_group[i] for i in range(self.num_arms)], self.q_values))}")
        else:  # 'uniform'
            self.q_values = np.zeros(self.num_arms)
            print(f"[BanditPriority] Initialized Q values uniformly (all zeros)")

    def __call__(self, data: dict[str, Any]):
        """Return a random priority (actual sampling is done via sample_arms)."""
        import random
        return random.random()

    def get_metrics(self) -> dict[str, float]:
        """Return bandit metrics for logging (Q-values and probabilities)."""
        q_vals = {
            f'bandit/{group}_q_value': self.q_values[self.group_to_arm[group]]
            for group in self.group_to_arm
        }
        probs = {
            f'bandit/{group}_prob': self.get_probs(self.method)[self.group_to_arm[group]]
            for group in self.group_to_arm
        }
        return {**q_vals, **probs}

    def init_bandit(self, dataset):
        """Initialize bandit arms from dataset groups.

        Creates mappings between data indices, groups, and arms.
        """
        self.idx_to_group = {idx: self.data_to_group(item) for idx, item in enumerate(dataset)}
        self.group_to_idx = {group: [] for group in self.idx_to_group.values()}
        for idx, group in self.idx_to_group.items():
            self.group_to_idx[group].append(idx)
        self.arm_to_group = {i: key for i, key in enumerate(self.group_to_idx.keys())}
        self.group_to_arm = {key: i for i, key in enumerate(self.group_to_idx.keys())}
        self.num_arms = len(self.group_to_idx)

        self.arm_to_idx = {i: [] for i in range(self.num_arms)}
        for group, arm in self.group_to_arm.items():
            self.arm_to_idx[arm].extend(self.group_to_idx[group])

        self.arm_visit_counts = np.zeros(self.num_arms, dtype=np.float64)

        if self.objective == 'progress':
            self.group_to_last_reward = {group: 0 for group in self.group_to_idx.keys()}

        print(f"[BanditPriority] Initialized with {self.num_arms} arms: {list(self.group_to_arm.keys())}")

    def get_probs(self, method: str) -> np.ndarray:
        """Compute sampling probabilities from Q-values.

        When ucb_coef > 0, adds a UCB exploration bonus c/sqrt(n_m + 1)
        to the Q-values before computing probabilities. This bonus shrinks
        naturally as each arm accumulates visits, providing principled
        cold-start exploration without hand-tuning a warmup length.

        Args:
            method: 'boltzmann', 'normalized_q', or 'greedy'.

        Returns:
            Array of probabilities for each arm.
        """
        q = self.q_values.copy()
        if self.ucb_coef > 0.0:
            q = q + self.ucb_coef / np.sqrt(self.arm_visit_counts + 1.0)

        if method == 'boltzmann':
            exp_q = np.exp(q / self.temperature)
            return exp_q / np.sum(exp_q)
        elif method == 'normalized_q':
            assert all(self.q_values >= 0), 'q_values should be non-negative for normalized_q method'
            clip_q = np.maximum(q, 0.01)
            return clip_q / np.sum(clip_q)
        elif method == 'greedy':
            exp_q = np.exp(q / self.temperature)
            return exp_q / np.sum(exp_q)
        else:
            raise ValueError(f'Invalid sample method: {method}')

    def sample_arms(self, num_samples: int, rng: np.random.Generator = None) -> np.ndarray:
        """Sample arms according to the configured method.

        Args:
            num_samples: Number of samples to draw.
            rng: Optional numpy Generator for reproducible sampling.  When
                 provided it is used instead of the global numpy random state.

        Returns:
            Array of arm indices.
        """
        import random
        _choice = rng.choice if rng is not None else np.random.choice

        if self.method == 'boltzmann':
            probs = self.get_probs('boltzmann')
            return _choice(self.num_arms, size=num_samples, p=probs)
        elif self.method == 'normalized_q':
            probs = self.get_probs('normalized_q')
            return _choice(self.num_arms, size=num_samples, p=probs)
        elif self.method == 'greedy':
            arms = []
            for _ in range(num_samples):
                if random.random() < self.epsilon:
                    max_arm = np.argmax(self.q_values)
                    arm_to_sample = random.randint(0, self.num_arms - 1)
                    while arm_to_sample == max_arm:
                        arm_to_sample = random.randint(0, self.num_arms - 1)
                    arms.append(arm_to_sample)
                else:
                    arms.append(np.argmax(self.q_values))
            return np.array(arms)
        else:
            raise ValueError(f'Invalid sample method: {self.method}')

    def update(self, *args, **kwargs):
        """Update Q-values based on advantages from the current batch.

        Required kwargs:
            data_info: List of extra_info dicts for each sample in batch.
            adv: Advantage tensor (batch_size, seq_len).
            response_mask: Mask for valid response tokens.
            rewards: (Optional) Token-level rewards for 'progress' objective.
            data_source: (Optional) List of data_source strings for domain extraction.
        """
        assert 'data_info' in kwargs, 'data_info is required for updating bandit priority'
        assert 'adv' in kwargs, 'adv is required for updating bandit priority'

        response_mask = kwargs['response_mask']
        data_info = kwargs['data_info']
        data_source = kwargs.get('data_source', None)

        if self.objective in ['adv', 'unnormalized_adv']:
            if self.objective == 'adv':
                obj = kwargs['adv']
            else:
                obj = kwargs['unnormalized_adv']

            # Compute mean absolute advantage per sequence
            obj = masked_mean(obj.abs(), response_mask, axis=-1)

            group_to_obj = defaultdict(list)
            for i, (data, obj_val) in enumerate(zip(data_info, obj)):
                ds = data_source[i] if data_source is not None else None
                group = self.batch_item_to_group(data, ds)
                group_to_obj[group].append(obj_val.item())
            for group, obj_vals in group_to_obj.items():
                group_to_obj[group] = np.mean(np.abs(obj_vals))

        elif self.objective == 'progress':
            assert 'rewards' in kwargs, 'rewards is required for updating bandit priority'
            rewards = kwargs['rewards']
            sequence_reward = rewards.sum(-1)
            group_to_reward = defaultdict(list)
            for i, (data, reward) in enumerate(zip(data_info, sequence_reward)):
                ds = data_source[i] if data_source is not None else None
                group = self.batch_item_to_group(data, ds)
                group_to_reward[group].append(reward.item())

            group_to_obj = {}
            for group in self.group_to_last_reward.keys():
                if group in group_to_reward:
                    group_to_reward[group] = np.mean(group_to_reward[group])
                else:
                    group_to_reward[group] = self.group_to_last_reward[group]
                group_to_obj[group] = group_to_reward[group] - self.group_to_last_reward[group]
                self.group_to_last_reward[group] = group_to_reward[group]

        else:
            raise ValueError(f'Invalid objective: {self.objective}')

        new_qs = np.zeros(self.num_arms)
        for group, obj_vals in group_to_obj.items():
            new_qs[self.group_to_arm[group]] = obj_vals
        self.update_q_values(new_qs)

    def batch_item_to_group(self, extra_info: dict, data_source: str = None) -> str:
        """Convert a batch item to its group identifier.

        Args:
            extra_info: The extra_info dict for this item.
            data_source: The data_source string (e.g., 'codegen__leetcode2k').
        """
        raise NotImplementedError("Subclass must implement batch_item_to_group")

    def update_q_values(self, new_q_values: np.ndarray):
        """Update Q-values using exponential moving average."""
        self.q_values = (1 - self.learning_rate) * self.q_values + self.learning_rate * new_q_values

    def record_arm_selected(self, arm: int) -> None:
        """Increment the visit count for the given arm (used by UCB bonus)."""
        self.arm_visit_counts[arm] += 1.0

    def data_to_group(self, data: dict) -> str:
        """Convert a data item to its group identifier."""
        raise NotImplementedError("Subclass must implement data_to_group")

    def extra_info_to_group(self, extra_info: dict) -> str:
        """Convert extra_info dict to its group identifier."""
        raise NotImplementedError("Subclass must implement extra_info_to_group")


class JointBandit(BanditPriority):
    """Bandit that groups samples by combining multiple features.

    For example, with feature=['difficulty', 'domain'], groups would be
    like 'easy-math', 'hard-code', etc.

    Special feature 'domain' extracts the domain from data_source field
    (e.g., 'codegen__leetcode2k' -> 'codegen').
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _extract_domain(self, data_source: str) -> str:
        """Extract domain from data_source string.

        E.g., 'codegen__leetcode2k' -> 'codegen'
        """
        if data_source and '__' in data_source:
            return data_source.split('__')[0]
        return data_source or 'unknown'

    def _get_feature_value(self, feature: str, extra_info: dict, data_source: str = None) -> str:
        """Get the value of a feature from extra_info or data_source."""
        if feature == 'domain':
            # Special handling: extract domain from data_source
            if data_source:
                return self._extract_domain(data_source)
            # Fallback: try to get from extra_info
            return extra_info.get('domain', 'unknown')
        else:
            # Normal feature: get from extra_info
            return str(extra_info.get(feature, 'unknown'))

    def batch_item_to_group(self, extra_info: dict, data_source: str = None) -> str:
        """Convert a batch item to group by joining feature values."""
        values = [self._get_feature_value(f, extra_info, data_source) for f in self.feature]
        return '-'.join(values)

    def extra_info_to_group(self, extra_info: dict) -> str:
        """Convert extra_info to its group identifier (without a data_source)."""
        return self.batch_item_to_group(extra_info, None)

    def data_to_group(self, data: dict) -> str:
        """Convert data item to group."""
        extra_info = data.get('extra_info', {})
        data_source = data.get('data_source', None)
        return self.batch_item_to_group(extra_info, data_source)


class IndependentBandit(BanditPriority):
    """Bandit that maintains independent arms for each feature value.

    Unlike JointBandit, this doesn't combine features - each feature
    has its own set of arms.

    Special feature 'domain' extracts the domain from data_source field.
    """

    def __init__(self, *args, **kwargs):
        # Currently mirrors JointBandit's grouping; kept as a distinct type so a
        # config can request 'independent' without changing behavior.
        super().__init__(*args, **kwargs)

    def _extract_domain(self, data_source: str) -> str:
        """Extract domain from data_source string."""
        if data_source and '__' in data_source:
            return data_source.split('__')[0]
        return data_source or 'unknown'

    def _get_feature_value(self, feature: str, extra_info: dict, data_source: str = None) -> str:
        """Get the value of a feature from extra_info or data_source."""
        if feature == 'domain':
            if data_source:
                return self._extract_domain(data_source)
            return extra_info.get('domain', 'unknown')
        else:
            return str(extra_info.get(feature, 'unknown'))

    def batch_item_to_group(self, extra_info: dict, data_source: str = None) -> str:
        """Convert a batch item to group by joining feature values."""
        values = [self._get_feature_value(f, extra_info, data_source) for f in self.feature]
        return '-'.join(values)

    def extra_info_to_group(self, extra_info: dict) -> str:
        """Convert extra_info to its group identifier (without a data_source)."""
        return self.batch_item_to_group(extra_info, None)

    def data_to_group(self, data: dict) -> str:
        """Convert data item to group."""
        extra_info = data.get('extra_info', {})
        data_source = data.get('data_source', None)
        return self.batch_item_to_group(extra_info, data_source)


@dataclass
class TransferAwareConfig:
    """Configuration for transfer-aware bandit curriculum.

    Attributes:
        beta: Mixing coefficient for S = beta * Norm(R) + (1 - beta) * Norm(T).
              Default 0.5 (equal weight).
        transfer: TransferConfig for transferability metric settings.
        r_normalizer: NormalizerConfig for learnability signal R.
        t_normalizer: NormalizerConfig for transferability signal T.
    """
    beta: float = 0.5
    transfer: Optional[TransferConfig] = None
    r_normalizer: Optional[NormalizerConfig] = None
    t_normalizer: Optional[NormalizerConfig] = None

    def __post_init__(self):
        if self.transfer is None:
            self.transfer = TransferConfig()
        if self.r_normalizer is None:
            self.r_normalizer = NormalizerConfig(type='ema_zscore')
        if self.t_normalizer is None:
            self.t_normalizer = NormalizerConfig(type='ema_zscore')


class TransferAwareBandit(JointBandit):
    """Transfer-aware bandit that combines learnability and transferability.

    This bandit extends the standard SEC curriculum with a transfer-aware
    composite score:

        S_t = beta * Norm(R_t) + (1 - beta) * Norm(T_t)
        Q_{t+1}(c_t) = (1 - alpha) * Q_t(c_t) + alpha * S_t

    Where:
        - R_t: Learnability signal (mean |advantage|) for current domain c_t
        - T_t: Transferability signal (probe lift or gradient cosine)
        - Norm(): EMA-based normalization to scale signals
        - beta: Mixing coefficient (0 = pure transfer, 1 = pure learnability)

    Args:
        transfer_config: TransferAwareConfig with all transfer settings.
        **kwargs: Additional arguments passed to JointBandit.
    """

    def __init__(self, *args, **kwargs):
        # Extract transfer-aware config
        self.transfer_aware_config = self._parse_transfer_config(kwargs)

        # Initialize base bandit
        super().__init__(*args, **kwargs)

        # Initialize normalizers
        self.r_normalizer: RunningNormalizer = get_normalizer(
            self.transfer_aware_config.r_normalizer
        )
        self.t_normalizer: RunningNormalizer = get_normalizer(
            self.transfer_aware_config.t_normalizer
        )

        # Initialize transfer metric (will be set up after domain info is available)
        self.transfer_metric: Optional[TransferMetricBase] = None
        self._setup_transfer_metric()

        # Track metrics for logging
        self.last_raw_r: float = 0.0
        self.last_raw_t: float = 0.0
        self.last_norm_r: float = 0.0
        self.last_norm_t: float = 0.0
        self.last_composite_s: float = 0.0
        self.last_selected_domain: Optional[str] = None
        self.curriculum_step: int = 0
        # Per-arm cache of the most recent *normalized* R observed for each
        # domain.  We use this in Phase 2 (grad-cosine compare steps) so the
        # R contribution to non-sampled arms' Q is frozen at the value seen
        # when the arm was last sampled — re-normalizing stale raw R through
        # a moving r_normalizer state would let mean drift inflate the
        # z-score of early-sampled domains.
        self.last_norm_r_per_arm: dict[str, float] = {}

        transfer_type_str = self.transfer_aware_config.transfer.type
        transfer_metric_status = "None" if self.transfer_metric is None else type(self.transfer_metric).__name__
        print(f"[TransferAwareBandit] Initialized with beta={self.transfer_aware_config.beta}, "
              f"transfer_type={transfer_type_str}, transfer_metric={transfer_metric_status}")

    def _parse_transfer_config(self, kwargs: dict) -> TransferAwareConfig:
        """Parse transfer configuration from kwargs."""
        transfer_cfg = kwargs.pop('transfer', {})

        # Build TransferConfig
        transfer = TransferConfig(
            type=transfer_cfg.get('type', 'off'),
            beta=transfer_cfg.get('beta', 0.5),
            num_probe_domains=transfer_cfg.get('num_probe_domains', 2),
            probe_prompts_per_domain=transfer_cfg.get('probe_prompts_per_domain', 4),
            probe_rollout_n=transfer_cfg.get('probe_rollout_n', 1),
            probe_frequency=transfer_cfg.get('probe_frequency', 1),
            probe_ema_decay=transfer_cfg.get('probe_ema_decay', 0.9),
            grad_param_subset=transfer_cfg.get('grad_param_subset', 'all'),
            grad_batch_size=transfer_cfg.get('grad_batch_size', 4),
            grad_ema_decay=transfer_cfg.get('grad_ema_decay', 0.99),
            grad_projection_dim=transfer_cfg.get('grad_projection_dim', 1024),
            grad_compare_frequency=transfer_cfg.get('grad_compare_frequency', 1),
            grad_projection_seed=transfer_cfg.get('grad_projection_seed', 3407),
            grad_projection_method=transfer_cfg.get('grad_projection_method', 'count_sketch'),
            grad_scale_by_log_len=transfer_cfg.get('grad_scale_by_log_len', False),
            grad_normalize_before_ema=transfer_cfg.get('grad_normalize_before_ema', False),
            t_smooth_decay=transfer_cfg.get('t_smooth_decay', 0.8),
            t_cross_method=transfer_cfg.get('t_cross_method', 'zscore'),
            t_cross_std_floor=transfer_cfg.get('t_cross_std_floor', 0.01),
        )

        # Build normalizer configs
        r_norm_cfg = transfer_cfg.get('r_normalizer', {})
        r_normalizer = NormalizerConfig(
            type=r_norm_cfg.get('type', 'ema_zscore'),
            ema_decay=r_norm_cfg.get('ema_decay', 0.99),
            eps=r_norm_cfg.get('eps', 1e-8),
            warmup_steps=r_norm_cfg.get('warmup_steps', 5),
        )

        t_norm_cfg = transfer_cfg.get('t_normalizer', {})
        t_normalizer = NormalizerConfig(
            type=t_norm_cfg.get('type', 'ema_zscore'),
            ema_decay=t_norm_cfg.get('ema_decay', 0.99),
            eps=t_norm_cfg.get('eps', 1e-8),
            warmup_steps=t_norm_cfg.get('warmup_steps', 5),
        )

        return TransferAwareConfig(
            beta=transfer.beta,
            transfer=transfer,
            r_normalizer=r_normalizer,
            t_normalizer=t_normalizer,
        )

    def _setup_transfer_metric(self) -> None:
        """Setup the transfer metric after domain info is available."""
        all_domains = list(self.group_to_arm.keys())

        if self.transfer_aware_config.transfer.type == 'off':
            # No transfer metric needed
            self.transfer_metric = get_transfer_metric(
                self.transfer_aware_config.transfer,
                all_domains,
            )
        elif self.transfer_aware_config.transfer.type == 'probe_lift':
            # For probe_lift, we need domain_to_prompts
            # This will be provided during update via callback
            self.transfer_metric = None  # Will be set by sampler
        elif self.transfer_aware_config.transfer.type == 'grad_cosine':
            # For grad_cosine, we need the model
            # This will be provided during update via callback
            self.transfer_metric = None  # Will be set by sampler

    def set_transfer_metric(self, transfer_metric: TransferMetricBase) -> None:
        """Set the transfer metric (called by sampler after initialization).

        Args:
            transfer_metric: The transfer metric instance to use.
        """
        self.transfer_metric = transfer_metric
        print(f"[TransferAwareBandit] Transfer metric set: {type(transfer_metric).__name__}")

    def compute_composite_score(
        self,
        raw_r: float,
        raw_t: float,
    ) -> float:
        """Compute the composite score S = beta * Norm(R) + (1 - beta) * Norm(T).

        Updates both normalizers and the self.last_* logging fields — call
        this only for the *sampled* arm's fresh observation each step.  For
        non-sampled arms at compare steps, use the cached
        last_norm_r_per_arm + _compose_from_normalized instead so stale R
        isn't re-normalized through a drifted normalizer state.

        Args:
            raw_r: Raw learnability signal.
            raw_t: Raw transferability signal.

        Returns:
            Composite score S.
        """
        # Update normalizers with the fresh observation
        self.r_normalizer.update(raw_r)
        self.t_normalizer.update(raw_t)

        # Normalize signals against the (just-updated) running statistics
        norm_r = self.r_normalizer.normalize(raw_r)
        norm_t = self.t_normalizer.normalize(raw_t)

        # Store for logging
        self.last_raw_r = raw_r
        self.last_raw_t = raw_t
        self.last_norm_r = norm_r
        self.last_norm_t = norm_t

        composite = self._compose_from_normalized(norm_r, norm_t)
        self.last_composite_s = composite
        return composite

    def _compose_from_normalized(self, norm_r: float, norm_t: float) -> float:
        """Combine already-normalized R and T into the composite score.

        Used both by compute_composite_score (sampled arm) and by Phase 2
        at compare steps (non-sampled arms with cached norm_r).
        """
        if self.transfer_aware_config.transfer.type == 'off':
            return float(norm_r)
        beta = self.transfer_aware_config.beta
        return float(beta * norm_r + (1 - beta) * norm_t)

    def update(self, *args, **kwargs):
        """Update Q-values with transfer-aware composite score.

        This method extends the base update to:
        1. Compute learnability R_t from advantages
        2. Get transferability T_t from transfer metric (if enabled)
        3. Compute composite S_t = beta * Norm(R) + (1 - beta) * Norm(T)
        4. Update Q-values using S_t

        Required kwargs:
            data_info: List of extra_info dicts for each sample in batch.
            adv: Advantage tensor (batch_size, seq_len).
            response_mask: Mask for valid response tokens.
            data_source: List of data_source strings for domain extraction.

        Optional kwargs:
            transferability: Pre-computed transferability value (if using probe_lift).
            global_step: Current global step for seeding.
        """
        self.curriculum_step += 1

        assert 'data_info' in kwargs, 'data_info is required for updating bandit priority'
        assert 'adv' in kwargs, 'adv is required for updating bandit priority'

        response_mask = kwargs['response_mask']
        data_info = kwargs['data_info']
        data_source = kwargs.get('data_source', None)
        global_step = kwargs.get('global_step', self.curriculum_step)

        # Compute learnability R per group (same as base class)
        if self.objective in ['adv', 'unnormalized_adv']:
            if self.objective == 'adv':
                obj = kwargs['adv']
            else:
                obj = kwargs['unnormalized_adv']

            # Compute mean absolute advantage per sequence
            obj = masked_mean(obj.abs(), response_mask, axis=-1)

            group_to_obj = defaultdict(list)
            for i, (data, obj_val) in enumerate(zip(data_info, obj)):
                ds = data_source[i] if data_source is not None else None
                group = self.batch_item_to_group(data, ds)
                group_to_obj[group].append(obj_val.item())
            for group, obj_vals in group_to_obj.items():
                group_to_obj[group] = np.mean(np.abs(obj_vals))

        elif self.objective == 'progress':
            assert 'rewards' in kwargs, 'rewards is required for updating bandit priority'
            rewards = kwargs['rewards']
            sequence_reward = rewards.sum(-1)
            group_to_reward = defaultdict(list)
            for i, (data, reward) in enumerate(zip(data_info, sequence_reward)):
                ds = data_source[i] if data_source is not None else None
                group = self.batch_item_to_group(data, ds)
                group_to_reward[group].append(reward.item())

            group_to_obj = {}
            for group in self.group_to_last_reward.keys():
                if group in group_to_reward:
                    group_to_reward[group] = np.mean(group_to_reward[group])
                else:
                    group_to_reward[group] = self.group_to_last_reward[group]
                group_to_obj[group] = group_to_reward[group] - self.group_to_last_reward[group]
                self.group_to_last_reward[group] = group_to_reward[group]

        else:
            raise ValueError(f'Invalid objective: {self.objective}')

        # Track most recently sampled domain for logging / debugging.
        for group in group_to_obj.keys():
            self.last_selected_domain = group

        # Get transferability T — prefer per-domain scores when available.
        # For grad_cosine, last_domain_transfer is populated for ALL domains each
        # compare step (not just the sampled one), so we look up the sampled
        # domain's entry directly.  This avoids using a single stale EMA scalar
        # that was last updated when *this* domain was previously sampled.
        override_transferability = kwargs.get('transferability', None)
        ema_fallback = getattr(self.transfer_metric, 'ema_transferability', 0.0) if self.transfer_metric is not None else 0.0

        # Detect whether grad-cosine just refreshed T for all domains this step.
        # When True we extend the Q-update to non-sampled arms using their
        # cached norm_r + fresh T.
        compare_fired = (
            self.transfer_metric is not None
            and self.transfer_aware_config.transfer.type == 'grad_cosine'
            and getattr(self.transfer_metric, 'compare_frequency', 1) > 0
            and (self.transfer_metric.step_count % self.transfer_metric.compare_frequency) == 0
            and bool(self.transfer_metric.last_domain_transfer)
        )

        # Start from current Q-values so untouched arms become EMA no-ops
        # ((1-lr)*q + lr*q = q) rather than decaying toward zero, which is the
        # behavior np.zeros + EMA would produce for unsampled arms.
        new_qs = self.q_values.copy()

        # Phase 1: update sampled arms with fresh R + fresh T (full normalizer
        # update).  Cache the resulting norm_r for future Phase-2 lookups.
        #
        # T-value sourcing:
        #   - grad_cosine: per-domain entry from last_domain_transfer (the
        #     trainer-supplied scalar is an EMA of the most-recent sampled
        #     domain's T and does NOT differentiate domains, so we ignore it).
        #   - probe_lift / other types: trainer-supplied scalar is the only T
        #     signal available, so we use it as the override.
        for group, raw_r in group_to_obj.items():
            if self.transfer_metric is not None and self.transfer_aware_config.transfer.type == 'grad_cosine':
                transferability = self.transfer_metric.last_domain_transfer.get(group, ema_fallback)
            elif override_transferability is not None:
                transferability = override_transferability
            elif self.transfer_metric is not None:
                transferability = ema_fallback
            else:
                transferability = 0.0

            composite_s = self.compute_composite_score(raw_r, transferability)
            new_qs[self.group_to_arm[group]] = composite_s
            # Freeze this arm's R contribution at the value it took *now*; future
            # Phase-2 passes will reuse this instead of re-normalizing raw_r
            # through a drifted normalizer state.
            self.last_norm_r_per_arm[group] = self.last_norm_r

        # Phase 2: at grad-cosine compare steps, update non-sampled arms with
        # their cached norm_r and the freshly recomputed T.  No normalizer
        # updates here — stale R isn't a new observation, and the cached
        # norm_r already encodes "how this arm looked when last sampled."
        if compare_fired:
            sampled_groups = set(group_to_obj.keys())
            for group, arm_idx in self.group_to_arm.items():
                if group in sampled_groups:
                    continue
                if group not in self.transfer_metric.last_domain_transfer:
                    continue  # no T yet for this domain (e.g. before first compare)
                if group not in self.last_norm_r_per_arm:
                    continue  # arm not yet sampled post-warmup; no frozen norm_r
                cached_norm_r = self.last_norm_r_per_arm[group]
                fresh_t = self.transfer_metric.last_domain_transfer[group]
                norm_t = self.t_normalizer.normalize(fresh_t)  # no .update()
                new_qs[arm_idx] = self._compose_from_normalized(cached_norm_r, norm_t)

        self.update_q_values(new_qs)

    def get_metrics(self) -> dict[str, float]:
        """Return bandit metrics including transfer-aware components."""
        # Get base metrics (Q-values and probs)
        metrics = super().get_metrics()

        # Add transfer-aware metrics
        metrics.update({
            'bandit/raw_R': self.last_raw_r,
            'bandit/raw_T': self.last_raw_t,
            'bandit/norm_R': self.last_norm_r,
            'bandit/norm_T': self.last_norm_t,
            'bandit/composite_S': self.last_composite_s,
            'bandit/beta': self.transfer_aware_config.beta,
            'bandit/curriculum_step': self.curriculum_step,
        })

        # Add normalizer stats
        if hasattr(self.r_normalizer, 'mean_ema'):
            metrics['bandit/r_normalizer_mean'] = self.r_normalizer.mean_ema
        if hasattr(self.r_normalizer, 'var_ema'):
            metrics['bandit/r_normalizer_var'] = self.r_normalizer.var_ema
        if hasattr(self.t_normalizer, 'mean_ema'):
            metrics['bandit/t_normalizer_mean'] = self.t_normalizer.mean_ema

        # Add transfer metric stats
        if self.transfer_metric is not None:
            transfer_metrics = self.transfer_metric.get_metrics()
            if transfer_metrics:
                metrics.update(transfer_metrics)
        else:
            # Log that transfer_metric is None (for debugging)
            if self.transfer_aware_config.transfer.type != 'off':
                metrics['bandit/transfer_metric_missing'] = 1.0  # Flag that metric is missing

        return metrics

    def log_curriculum_decision(self, verbose: bool = False) -> str:
        """Generate a compact, interpretable log of the current curriculum state.

        Args:
            verbose: If True, include more detailed information.

        Returns:
            Formatted string for logging.
        """
        probs = self.get_probs(self.method)

        # Build compact summary
        lines = [f"[Curriculum Step {self.curriculum_step}]"]

        # Domain stats: Q-value and probability
        domain_stats = []
        for arm in range(self.num_arms):
            group = self.arm_to_group[arm]
            q = self.q_values[arm]
            p = probs[arm]
            domain_stats.append(f"{group}(Q={q:.3f},P={p:.2%})")
        lines.append("  Domains: " + " | ".join(domain_stats))

        # Transfer-aware stats
        if self.transfer_aware_config.transfer.type != 'off':
            lines.append(f"  Signals: R={self.last_raw_r:.4f}→{self.last_norm_r:.4f}, "
                        f"T={self.last_raw_t:.4f}→{self.last_norm_t:.4f}, "
                        f"S={self.last_composite_s:.4f} (β={self.transfer_aware_config.beta})")
        else:
            lines.append(f"  Learnability: R={self.last_raw_r:.4f}→{self.last_norm_r:.4f}")

        return "\n".join(lines)

    def state_dict(self) -> dict:
        """Return state for checkpointing."""
        state = {
            'q_values': self.q_values.tolist(),
            'arm_visit_counts': self.arm_visit_counts.tolist(),
            'curriculum_step': self.curriculum_step,
            'r_normalizer': self.r_normalizer.state_dict(),
            't_normalizer': self.t_normalizer.state_dict(),
            'last_raw_r': self.last_raw_r,
            'last_raw_t': self.last_raw_t,
            'last_norm_r': self.last_norm_r,
            'last_norm_t': self.last_norm_t,
            'last_composite_s': self.last_composite_s,
            'last_norm_r_per_arm': dict(self.last_norm_r_per_arm),
        }

        if self.transfer_metric is not None:
            state['transfer_metric'] = self.transfer_metric.state_dict()

        return state

    def load_state_dict(self, state: dict) -> None:
        """Load state from checkpoint."""
        if 'q_values' in state:
            self.q_values = np.array(state['q_values'])
        if 'arm_visit_counts' in state:
            self.arm_visit_counts = np.array(state['arm_visit_counts'], dtype=np.float64)
        if 'curriculum_step' in state:
            self.curriculum_step = state['curriculum_step']
        if 'r_normalizer' in state:
            self.r_normalizer.load_state_dict(state['r_normalizer'])
        if 't_normalizer' in state:
            self.t_normalizer.load_state_dict(state['t_normalizer'])
        if 'last_raw_r' in state:
            self.last_raw_r = state['last_raw_r']
        if 'last_raw_t' in state:
            self.last_raw_t = state['last_raw_t']
        if 'last_norm_r' in state:
            self.last_norm_r = state['last_norm_r']
        if 'last_norm_t' in state:
            self.last_norm_t = state['last_norm_t']
        if 'last_composite_s' in state:
            self.last_composite_s = state['last_composite_s']
        if 'last_norm_r_per_arm' in state:
            self.last_norm_r_per_arm = {k: float(v) for k, v in state['last_norm_r_per_arm'].items()}
        if 'transfer_metric' in state and self.transfer_metric is not None:
            self.transfer_metric.load_state_dict(state['transfer_metric'])
