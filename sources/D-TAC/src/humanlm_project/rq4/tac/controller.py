"""Bind official TAC learnability and transfer updates to HumanLM's state names."""
import numpy as np
import torch

from humanlm_project.rq4.tac._upstream.priority import TransferAwareBandit
from humanlm_project.rq4.tac._upstream.transfer_metrics import GradientCosineMetric
from humanlm_project.rq4.tac.config import ARMS, PROJECTION_DIM, SETTINGS


def new_controller():
    # All six arms have the same underlying frozen rows. One marker per arm
    # reproduces the official frequency prior without loading or tokenizing rows.
    """Create the six-arm controller with the pinned transfer metric and settings."""
    settings = {k: SETTINGS[k] for k in
                ("lr", "ucb_coef", "temperature", "method", "objective",
                 "initial_distribution", "warmup_rounds", "transfer")}
    controller = TransferAwareBandit(
        **settings,
        feature=["state_name"],
        dataset=[{"extra_info": {"state_name": arm}} for arm in ARMS],
    )
    controller.set_transfer_metric(
        GradientCosineMetric(controller.transfer_aware_config.transfer, list(ARMS))
    )
    return controller


def observe(controller, task, advantages, mask, projection, step):
    """Update the controller from the selected task's masked advantages and gradient sketch."""
    advantages = advantages.detach().float().cpu()
    mask = mask.detach().bool().cpu()
    sketch = torch.as_tensor(projection, dtype=torch.float32, device="cpu")
    if sketch.shape != (PROJECTION_DIM,) or not torch.isfinite(sketch).all():
        raise RuntimeError("TAC projection is missing, malformed or nonfinite")
    if not torch.isfinite(advantages[mask]).all():
        raise RuntimeError("TAC saw a nonfinite native GRPO advantage")
    transfer = controller.transfer_metric
    valid = bool(torch.linalg.vector_norm(sketch) > 1e-8)
    frequency = transfer.compare_frequency
    if valid:
        transfer.update_from_projected_gradient(task, sketch, response_len=1.0)
    else:
        # A zero gradient has no direction. Don't decay EMA toward zero or
        # trigger the all-arm Q update on the basis of an old transfer matrix.
        transfer.step_count += 1
        transfer.compare_frequency = 0
    try:
        controller.update(data_info=[{"state_name": task}] * len(advantages),
                          adv=advantages, response_mask=mask, global_step=step)
    finally:
        transfer.compare_frequency = frequency
    if not np.isfinite(controller.q_values).all():
        raise RuntimeError("TAC controller produced a nonfinite Q-value")
    return valid
