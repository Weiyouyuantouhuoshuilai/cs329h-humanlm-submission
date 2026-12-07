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
Transfer metrics for curriculum learning.

This module implements transferability metrics that measure whether updating
on a given domain helps other domains:

1. Probe Rollout Lift: Measures improvement in learnability on probe domains
   after a policy update.

2. Gradient Cosine Proxy: Cheap approximation using gradient alignment between
   current domain and a mixed-domain reference gradient.
"""

from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np
import torch


@dataclass
class TransferConfig:
    """Configuration for transfer metrics.

    Attributes:
        type: Transfer metric type - 'probe_lift', 'grad_cosine', or 'off'.
        beta: Mixing coefficient between learnability (R) and transferability (T).
              S = beta * Norm(R) + (1 - beta) * Norm(T). Default 0.5.

        # Probe lift settings
        num_probe_domains: Number of probe domains to sample per decision (default 2).
        probe_prompts_per_domain: Number of prompts per probe domain (default 4).
        probe_rollout_n: Number of rollouts per probe prompt (default 1).
        probe_frequency: Compute probe lift every N curriculum decisions (default 1).
        probe_ema_decay: EMA decay for carrying forward T when skipping probe (default 0.9).

        # Projected gradient settings
        grad_param_subset: Parameter subset for gradient computation.
                          Options: 'all', 'last_n_layers:N', 'adapter'.
        grad_ema_decay: EMA decay for per-domain projected gradient state S_i.
        grad_projection_dim: Random projection dimension D.
        grad_compare_frequency: Compare S_i with other S_j every K steps.
        grad_projection_seed: Seed for deterministic random projection hashing.
        grad_projection_method: Projection algorithm – "count_sketch" (default),
            "rademacher_jl" (TRAK-style Rademacher JL), or "normal_jl" (Gaussian JL).
    """
    type: str = 'off'
    beta: float = 0.5

    # Probe lift settings
    num_probe_domains: int = 2
    probe_prompts_per_domain: int = 4
    probe_rollout_n: int = 1
    probe_frequency: int = 1
    probe_ema_decay: float = 0.9

    # Gradient cosine settings
    grad_param_subset: str = 'all'
    grad_batch_size: int = 4
    grad_ema_decay: float = 0.99
    grad_projection_dim: int = 1024
    grad_compare_frequency: int = 1
    grad_projection_seed: int = 3407
    grad_projection_method: str = 'count_sketch'
    # Scale per-step projected gradient by log(response_len) before EMA update.
    # Off by default — response length varies systematically across domains and
    # the scaling biases the EMA direction toward long-response domains.
    grad_scale_by_log_len: bool = False
    # L2-normalize each step's projected gradient before EMA update.  Removes
    # per-step magnitude variance so the EMA is a pure direction average.
    grad_normalize_before_ema: bool = False
    # Per-domain temporal EMA smoothing of the raw mean-cosine T values, applied
    # before cross-domain normalization.  Damps per-step noise (T_d is recomputed
    # every compare step as *other* domains' EMAs move).  1.0 disables smoothing.
    t_smooth_decay: float = 0.8
    # Cross-domain normalization method applied to the smoothed T values:
    #   'zscore' (default): (T - mean)/std  -> mean 0, ~unit std, matches R.
    #   'minmax'          : (T - min)/(max-min) -> [0, 1].
    t_cross_method: str = 'zscore'
    # Floor for the cross-domain scale (std for zscore, range for minmax), applied
    # to an EMA-smoothed scale rather than the raw per-step value.  Prevents the
    # divide-by-tiny spikes that the original raw z-score suffered.
    t_cross_std_floor: float = 0.01


class TransferMetricBase:
    """Base class for transfer metrics."""

    def __init__(self, config: TransferConfig, all_domains: list[str]):
        """Initialize transfer metric.

        Args:
            config: TransferConfig with settings.
            all_domains: List of all domain names in the dataset.
        """
        self.config = config
        self.all_domains = all_domains
        self.step_count = 0
        self.last_transferability = 0.0
        self.ema_transferability = 0.0

        # Per-probe-domain deltas for logging
        self.last_probe_deltas: dict[str, float] = {}

    def compute_transferability(self, *args, **kwargs) -> float:
        """Compute transferability metric T_t.

        Returns:
            Transferability score (higher = better transfer).
        """
        raise NotImplementedError

    def get_metrics(self) -> dict[str, float]:
        """Return metrics for logging."""
        metrics = {
            'transfer/raw_T': self.last_transferability,
            'transfer/ema_T': self.ema_transferability,
        }
        for domain, delta in self.last_probe_deltas.items():
            metrics[f'transfer/probe_delta/{domain}'] = delta
        return metrics

    def state_dict(self) -> dict:
        """Return state for checkpointing."""
        return {
            'step_count': self.step_count,
            'last_transferability': self.last_transferability,
            'ema_transferability': self.ema_transferability,
        }

    def load_state_dict(self, state: dict) -> None:
        """Load state from checkpoint."""
        self.step_count = state.get('step_count', 0)
        self.last_transferability = state.get('last_transferability', 0.0)
        self.ema_transferability = state.get('ema_transferability', 0.0)


class ProbeLiftMetric(TransferMetricBase):
    """Probe rollout lift metric for measuring transferability.

    After a policy update on domain c_t:
    1. Sample probe domains P_t from other domains
    2. For each probe domain j, compute mean reward under theta_t and theta_{t+1}
    3. T_t = mean_{j in P_t} [mean_reward(theta_{t+1}) - mean_reward(theta_t)]

    Note: Uses REWARD lift (not advantage lift) for transferability.
    Advantage is only used for learnability signal R.
    """

    def __init__(
        self,
        config: TransferConfig,
        all_domains: list[str],
        domain_to_prompts: dict[str, list[Any]],
    ):
        """Initialize probe lift metric.

        Args:
            config: TransferConfig with probe lift settings.
            all_domains: List of all domain names.
            domain_to_prompts: Mapping from domain to list of prompts for probing.
        """
        super().__init__(config, all_domains)
        self.domain_to_prompts = domain_to_prompts

        # Pre-select probe prompts per domain (fixed for consistency)
        self.domain_to_probe_prompts: dict[str, list[Any]] = {}
        for domain, prompts in domain_to_prompts.items():
            n_probe = min(len(prompts), config.probe_prompts_per_domain)
            # Use deterministic selection for reproducibility
            indices = np.linspace(0, len(prompts) - 1, n_probe, dtype=int)
            self.domain_to_probe_prompts[domain] = [prompts[i] for i in indices]

    def select_probe_domains(self, current_domain: str, seed: Optional[int] = None) -> list[str]:
        """Select probe domains excluding the current domain.

        Args:
            current_domain: The domain that was just trained on.
            seed: Optional random seed for reproducibility.

        Returns:
            List of probe domain names.
        """
        other_domains = [d for d in self.all_domains if d != current_domain]
        if not other_domains:
            return []

        n_probe = min(len(other_domains), self.config.num_probe_domains)

        if seed is not None:
            rng = np.random.RandomState(seed)
        else:
            rng = np.random

        probe_domains = rng.choice(other_domains, size=n_probe, replace=False).tolist()
        return probe_domains

    def compute_transferability(
        self,
        current_domain: str,
        compute_advantage_fn: Callable[[list[Any], str], float],
        global_step: int,
    ) -> float:
        """Compute probe lift transferability.

        The probe rollouts are run in the trainer; the callback returns the
        reward delta (post - pre) per probe domain, which is averaged here.

        Args:
            current_domain: The domain that was just trained on.
            compute_advantage_fn: Callback mapping (prompts, domain) to the reward
                delta mean_reward(post) - mean_reward(pre) for that domain.
            global_step: Current global training step (used to seed probe selection).

        Returns:
            Transferability score T_t (mean reward lift across probe domains).
        """
        self.step_count += 1

        # Check if we should compute probe lift this step
        if self.step_count % self.config.probe_frequency != 0:
            # Return EMA-smoothed value
            return self.ema_transferability

        # Select probe domains
        probe_domains = self.select_probe_domains(current_domain, seed=global_step)

        if not probe_domains:
            self.last_transferability = 0.0
            self.last_probe_deltas = {}
            return 0.0

        # Average the reward lift over the selected probe domains.
        deltas = []
        self.last_probe_deltas = {}

        for probe_domain in probe_domains:
            probe_prompts = self.domain_to_probe_prompts.get(probe_domain, [])
            if not probe_prompts:
                continue

            delta = compute_advantage_fn(probe_prompts, probe_domain)
            deltas.append(delta)
            self.last_probe_deltas[probe_domain] = delta

        if deltas:
            self.last_transferability = float(np.mean(deltas))
        else:
            self.last_transferability = 0.0

        # Update EMA
        decay = self.config.probe_ema_decay
        self.ema_transferability = (
            decay * self.ema_transferability +
            (1 - decay) * self.last_transferability
        )

        return self.last_transferability


class GradientCosineMetric(TransferMetricBase):
    """Projected-gradient transferability metric.

    Maintains per-domain EMA states in projected space:
        S_i <- alpha * S_i + (1 - alpha) * v_t
    where:
        v_t = P^T g_t * log(len(y))

    Every K steps:
        Transfer(i) = mean_{j != i} cosine(S_i, S_j)
    """

    def __init__(
        self,
        config: TransferConfig,
        all_domains: list[str],
        model: Optional[torch.nn.Module] = None,
    ):
        """Initialize gradient cosine metric.

        Args:
            config: TransferConfig with gradient settings.
            all_domains: List of all domain names.
            model: The model to compute gradients from. Can be None and set later via set_model().
        """
        super().__init__(config, all_domains)
        self.model = model
        self.projection_dim = int(config.grad_projection_dim)
        self.compare_frequency = max(1, int(getattr(config, "grad_compare_frequency", 1)))
        self.alpha = float(config.grad_ema_decay)
        self.scale_by_log_len = bool(getattr(config, "grad_scale_by_log_len", False))
        self.normalize_before_ema = bool(getattr(config, "grad_normalize_before_ema", False))
        self.t_smooth_decay = float(getattr(config, "t_smooth_decay", 0.8))
        self.t_cross_method = str(getattr(config, "t_cross_method", "zscore"))
        self.t_cross_std_floor = float(getattr(config, "t_cross_std_floor", 0.01))
        self._eps = 1e-8
        # Per-domain projected EMA state S_i
        self.domain_projected_ema: dict[str, torch.Tensor] = {}
        self.last_domain_transfer: dict[str, float] = {}
        self.last_pairwise_transfer: dict[str, float] = {}
        # Raw (un-z-scored) cosine values for all domains — populated each compare step
        self._last_all_transfers: dict[str, float] = {}
        # Temporally-smoothed per-domain T (EMA of raw mean-cosines), the input
        # to cross-domain normalization.
        self._t_smooth: dict[str, float] = {}
        # EMA-smoothed cross-domain scale (std for zscore, range for minmax),
        # used as a stable normalization denominator.
        self._t_cross_scale_ema: Optional[float] = None

    def set_model(self, model: torch.nn.Module) -> None:
        """Attach the model used for gradient extraction."""
        self.model = model

    def _update_domain_state(self, domain: str, projected_grad: torch.Tensor) -> None:
        vec = projected_grad.detach().float().cpu()
        prev = self.domain_projected_ema.get(domain, None)
        if prev is None:
            self.domain_projected_ema[domain] = vec
            return
        self.domain_projected_ema[domain] = self.alpha * prev + (1.0 - self.alpha) * vec

    def _cosine(self, a: torch.Tensor, b: torch.Tensor) -> float:
        denom = torch.norm(a) * torch.norm(b)
        if denom <= self._eps:
            return 0.0
        return float(torch.dot(a, b) / denom)

    def _compute_all_domain_transfers(self) -> dict[str, float]:
        """Compute mean cosine similarity for every known domain against all others.

        Returns a dict mapping domain -> mean cosine with all other domains.
        Only includes domains that have an EMA state.
        """
        all_domains = list(self.domain_projected_ema.keys())
        result: dict[str, float] = {}
        for d in all_domains:
            cur = self.domain_projected_ema[d]
            cos_vals = [self._cosine(cur, self.domain_projected_ema[d2])
                        for d2 in all_domains if d2 != d]
            result[d] = float(np.mean(cos_vals)) if cos_vals else 0.0
        return result

    def _compute_full_pairwise_map(self) -> dict[str, float]:
        """Compute cosine similarity for every ordered pair of domains."""
        all_domains = list(self.domain_projected_ema.keys())
        pairwise: dict[str, float] = {}
        for d1 in all_domains:
            for d2 in all_domains:
                if d1 == d2:
                    continue
                key = f"{d1}=>{d2}"
                pairwise[key] = self._cosine(
                    self.domain_projected_ema[d1],
                    self.domain_projected_ema[d2],
                )
        return pairwise

    def _smooth_and_cross_normalize(self, raw_transfers: dict[str, float]) -> dict[str, float]:
        """Temporal-smooth per-domain T, then normalize across domains.

        Two orthogonal normalizations:
          1. Temporal EMA per domain (t_smooth_decay) — damps per-step noise,
             since T_d is recomputed every compare step as other domains' EMAs
             move.
          2. Cross-domain normalization (t_cross_method) — separates the domains
             onto a fixed scale:
               'zscore': (T - mean)/scale -> mean 0, ~unit std, matches R.
               'minmax': (T - min)/scale  -> [0, 1].
             The scale (std or range) is EMA-smoothed and floored at
             t_cross_std_floor, so a step where the domains cluster cannot blow
             up the score (the failure mode of the original raw z-score).
        """
        # 1. Temporal smoothing per domain.
        sd = self.t_smooth_decay
        for d, v in raw_transfers.items():
            prev = self._t_smooth.get(d, None)
            self._t_smooth[d] = v if prev is None else sd * prev + (1.0 - sd) * v
        smoothed = {d: self._t_smooth[d] for d in raw_transfers}
        if len(smoothed) < 2:
            return dict(smoothed)
        # 2. Cross-domain normalization with EMA-smoothed, floored scale.
        vals = np.array(list(smoothed.values()), dtype=float)
        if self.t_cross_method == 'minmax':
            center = float(np.min(vals))
            scale = float(np.max(vals) - np.min(vals))
        else:  # 'zscore'
            center = float(np.mean(vals))
            scale = float(np.std(vals))
        if self._t_cross_scale_ema is None:
            self._t_cross_scale_ema = scale
        else:
            self._t_cross_scale_ema = 0.9 * self._t_cross_scale_ema + 0.1 * scale
        denom = max(self._t_cross_scale_ema, self.t_cross_std_floor)
        normalized = {d: float((v - center) / denom) for d, v in smoothed.items()}
        if self.t_cross_method == 'minmax':
            normalized = {d: float(np.clip(x, 0.0, 1.0)) for d, x in normalized.items()}
        return normalized

    def update_from_projected_gradient(
        self,
        current_domain: str,
        projected_grad: torch.Tensor,
        response_len: float,
    ) -> float:
        """Update metric from projected gradient vector for current domain.

        After updating the EMA state for *current_domain*, recomputes cosine
        similarities for **all** domains against each other and z-scores them
        together.  Because cosine computation is cheap (dot products between
        cached projection vectors), refreshing every domain's T at once costs
        almost nothing and ensures no domain carries a stale transferability
        score just because it hasn't been sampled recently.
        """
        self.step_count += 1
        step_vec = projected_grad
        if self.scale_by_log_len:
            step_vec = step_vec * float(np.log(max(response_len, 1.0)))
        if self.normalize_before_ema:
            norm = torch.norm(step_vec)
            if float(norm) > self._eps:
                step_vec = step_vec / norm
        self._update_domain_state(current_domain, step_vec)
        should_compare = (self.step_count % self.compare_frequency) == 0
        if should_compare:
            # Update T for ALL domains, not just the sampled one.
            # Pipeline: raw mean-cosine -> temporal EMA smooth -> cross-domain
            # z-score (R-matched scale).  The external T normalizer is set to
            # identity, so this is the final T the bandit consumes.
            raw_transfers = self._compute_all_domain_transfers()
            self._last_all_transfers = raw_transfers
            normalized = self._smooth_and_cross_normalize(raw_transfers)
            self.last_domain_transfer.update(normalized)
            self.last_transferability = self.last_domain_transfer.get(current_domain, 0.0)
            self.last_pairwise_transfer = self._compute_full_pairwise_map()
        decay = self.config.probe_ema_decay
        self.ema_transferability = (
            decay * self.ema_transferability + (1 - decay) * self.last_transferability
        )
        return self.last_transferability

    def compute_transferability(
        self,
        current_domain_grad: Optional[torch.Tensor] = None,
    ) -> float:
        """Return the current EMA transferability.

        The per-domain state is normally updated through
        update_from_projected_gradient(); this method exposes the smoothed value
        for callers that only need to read it.
        """
        if current_domain_grad is not None:
            self.last_transferability = float(current_domain_grad.mean().item())
        return self.ema_transferability

    def get_metrics(self) -> dict[str, float]:
        metrics = super().get_metrics()
        metrics["transfer/grad_projection_dim"] = float(self.projection_dim)
        metrics["transfer/grad_compare_frequency"] = float(self.compare_frequency)
        if self._t_cross_scale_ema is not None:
            metrics["transfer/cross_domain_scale_ema"] = float(self._t_cross_scale_ema)
        # Raw per-domain mean cosine (before any normalization).
        for domain, val in self._last_all_transfers.items():
            metrics[f"transfer/domain_cosine_raw/{domain}"] = float(val)
        # Temporally-smoothed raw cosine (input to cross-domain z-score).
        for domain, val in self._t_smooth.items():
            metrics[f"transfer/domain_cosine_smoothed/{domain}"] = float(val)
        # Final cross-domain z-scored T fed to the bandit (R-matched scale).
        for domain, val in self.last_domain_transfer.items():
            metrics[f"transfer/domain_cosine_normalized/{domain}"] = float(val)
        for key, val in self.last_pairwise_transfer.items():
            metrics[f"transfer/pairwise/{key.replace('=>', '__to__')}"] = float(val)
        return metrics

    def state_dict(self) -> dict:
        state = super().state_dict()
        state['domain_projected_ema'] = {
            k: v.numpy().tolist() for k, v in self.domain_projected_ema.items()
        }
        state['last_domain_transfer'] = dict(self.last_domain_transfer)
        state['last_pairwise_transfer'] = dict(self.last_pairwise_transfer)
        state['_last_all_transfers'] = dict(self._last_all_transfers)
        state['_t_smooth'] = dict(self._t_smooth)
        state['_t_cross_scale_ema'] = self._t_cross_scale_ema
        return state

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        self.domain_projected_ema = {
            k: torch.tensor(v, dtype=torch.float32)
            for k, v in state.get('domain_projected_ema', {}).items()
        }
        self.last_domain_transfer = {
            k: float(v) for k, v in state.get('last_domain_transfer', {}).items()
        }
        self.last_pairwise_transfer = {
            k: float(v) for k, v in state.get('last_pairwise_transfer', {}).items()
        }
        self._last_all_transfers = {
            k: float(v) for k, v in state.get('_last_all_transfers', {}).items()
        }
        self._t_smooth = {
            k: float(v) for k, v in state.get('_t_smooth', {}).items()
        }
        cross_scale = state.get('_t_cross_scale_ema', None)
        self._t_cross_scale_ema = float(cross_scale) if cross_scale is not None else None


class NoTransferMetric(TransferMetricBase):
    """Dummy metric when transfer is disabled."""

    def compute_transferability(self, *args, **kwargs) -> float:
        """Always returns 0 when transfer is disabled."""
        return 0.0

    def get_metrics(self) -> dict[str, float]:
        """Return empty metrics."""
        return {}


def get_transfer_metric(
    config: TransferConfig,
    all_domains: list[str],
    domain_to_prompts: Optional[dict[str, list[Any]]] = None,
    model: Optional[torch.nn.Module] = None,
) -> TransferMetricBase:
    """Factory function to create the appropriate transfer metric.

    Args:
        config: TransferConfig specifying the type and parameters.
        all_domains: List of all domain names.
        domain_to_prompts: Mapping from domain to prompts (required for probe_lift).
        model: PyTorch model (required for grad_cosine).

    Returns:
        TransferMetricBase instance.
    """
    if config.type == 'off':
        return NoTransferMetric(config, all_domains)

    elif config.type == 'probe_lift':
        if domain_to_prompts is None:
            raise ValueError("domain_to_prompts required for probe_lift metric")
        return ProbeLiftMetric(config, all_domains, domain_to_prompts)

    elif config.type == 'grad_cosine':
        # Model can be None initially and set later via set_model()
        return GradientCosineMetric(config, all_domains, model)

    else:
        raise ValueError(f"Unknown transfer metric type: {config.type}. "
                        f"Available: 'off', 'probe_lift', 'grad_cosine'")
