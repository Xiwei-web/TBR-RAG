from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(slots=True)
class DPOBatchMetrics:
    loss: torch.Tensor
    chosen_reward_mean: float
    rejected_reward_mean: float
    reward_margin_mean: float


def compute_sequence_logps(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shifted_logits = logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    valid_mask = shifted_labels != -100
    safe_labels = shifted_labels.masked_fill(~valid_mask, 0)
    token_logps = F.log_softmax(shifted_logits, dim=-1)
    gathered = token_logps.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    gathered = gathered * valid_mask
    return gathered.sum(dim=-1)


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float,
) -> DPOBatchMetrics:
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    margins = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(margins).mean()
    return DPOBatchMetrics(
        loss=loss,
        chosen_reward_mean=float(chosen_rewards.mean().detach().cpu()),
        rejected_reward_mean=float(rejected_rewards.mean().detach().cpu()),
        reward_margin_mean=float(margins.mean().detach().cpu()),
    )
