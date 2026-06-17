"""Component 6 — MGPO: MaxEnt-Guided Policy Optimization (RLVR).

MGPO is a GRPO-style method. Recap of GRPO: for each prompt, sample a *group* of
G completions, score each with a verifier, and use the group's mean as the
baseline so the advantage is just the within-group standardized reward — no
learned critic needed.

MGPO's addition: weight each prompt-group by a **maximum-entropy term** that is
largest when the current policy's pass rate p is near 0.5 and vanishes as p -> 0
or p -> 1. Intuition: a group where every sample is right (or every sample is
wrong) produces almost no usable gradient and mostly adds variance. The most
*informative* prompts are the ones the policy is currently uncertain about. The
Bernoulli entropy H(p) = -p·log p - (1-p)·log(1-p) is exactly that bump,
peaking at p = 0.5.

This module implements the loss math in pure numpy so it's testable without a
GPU, plus a torch-shaped `policy_gradient` you can drop into a real loop.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from ..types import Trajectory


# --------------------------------------------------------------------------- #
# Core MGPO math (numpy, dependency-light, unit-tested)
# --------------------------------------------------------------------------- #
def group_advantages(rewards: Sequence[float], eps: float = 1e-6) -> np.ndarray:
    """GRPO advantage: standardize rewards within the group.

        A_i = (r_i - mean(r)) / (std(r) + eps)

    A constant-reward group yields all-zero advantages (no signal), which is
    exactly what MGPO's weight will also suppress.
    """
    r = np.asarray(rewards, dtype=np.float64)
    return (r - r.mean()) / (r.std() + eps)


def bernoulli_entropy(p: float) -> float:
    """H(p) in nats, with the standard 0·log0 = 0 convention."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log(p) + (1 - p) * math.log(1 - p))


def maxent_weight(pass_rate: float, beta: float = 1.0,
                  floor: float = 0.0) -> float:
    """MGPO prompt weight: emphasize 'neither too easy nor too hard'.

    Normalized so the peak (p = 0.5) maps to 1.0. `beta` sharpens/softens the
    bump; `floor` keeps a little signal on saturated groups if desired.
    """
    h = bernoulli_entropy(pass_rate) / math.log(2)  # in [0, 1]
    w = h ** beta
    return floor + (1.0 - floor) * w


@dataclass
class MGPOConfig:
    group_size: int = 8           # completions sampled per prompt (G)
    beta: float = 1.0             # MaxEnt weight sharpness
    weight_floor: float = 0.0     # min weight for saturated groups
    clip_eps: float = 0.2         # PPO-style ratio clip
    kl_coef: float = 0.0          # optional KL-to-ref penalty
    adv_eps: float = 1e-6
    normalize_weights: bool = True  # normalize weights across the batch


@dataclass
class GroupLoss:
    loss: float
    weight: float
    pass_rate: float
    mean_advantage: float


class MGPO:
    """MaxEnt-Guided Policy Optimization.

    The two public entry points:
      * `group_loss`   — scalar surrogate loss for one prompt's group (numpy),
                         used in tests and to reason about the objective.
      * `batch_update` — aggregate a batch of groups into a single weighted loss
                         and return diagnostics.
    """

    def __init__(self, config: MGPOConfig = MGPOConfig()):
        self.cfg = config

    # -- per-group surrogate ------------------------------------------------ #
    def group_loss(
        self,
        rewards: Sequence[float],
        logprobs: Sequence[float],
        old_logprobs: Optional[Sequence[float]] = None,
        ref_logprobs: Optional[Sequence[float]] = None,
    ) -> GroupLoss:
        """Weighted, clipped policy-gradient surrogate for one group.

        `logprobs` are the (summed) log-probs of each completion under the
        current policy; `old_logprobs` under the sampling policy (defaults to
        current => ratio 1). Rewards are verifier scores in [0, 1].
        """
        rewards = np.asarray(rewards, dtype=np.float64)
        logp = np.asarray(logprobs, dtype=np.float64)
        old = np.asarray(old_logprobs if old_logprobs is not None else logprobs,
                         dtype=np.float64)

        adv = group_advantages(rewards, self.cfg.adv_eps)
        pass_rate = float((rewards >= 1.0).mean())
        w = maxent_weight(pass_rate, self.cfg.beta, self.cfg.weight_floor)

        ratio = np.exp(logp - old)
        unclipped = ratio * adv
        clipped = np.clip(ratio, 1 - self.cfg.clip_eps, 1 + self.cfg.clip_eps) * adv
        # maximize min(unclipped, clipped) => minimize the negative
        surrogate = -np.minimum(unclipped, clipped).mean()

        kl = 0.0
        if ref_logprobs is not None and self.cfg.kl_coef > 0:
            ref = np.asarray(ref_logprobs, dtype=np.float64)
            kl = float(np.mean(logp - ref))  # simple KL estimate
            surrogate = surrogate + self.cfg.kl_coef * kl

        return GroupLoss(
            loss=float(w * surrogate),
            weight=float(w),
            pass_rate=pass_rate,
            mean_advantage=float(adv.mean()),
        )

    # -- batch aggregation -------------------------------------------------- #
    def batch_update(self, groups: list[dict]) -> dict:
        """Aggregate per-group losses into one batch loss + diagnostics.

        Each group dict needs keys: rewards, logprobs, and optionally
        old_logprobs / ref_logprobs.
        """
        results = [
            self.group_loss(
                g["rewards"], g["logprobs"],
                g.get("old_logprobs"), g.get("ref_logprobs"),
            )
            for g in groups
        ]
        weights = np.array([r.weight for r in results])
        losses = np.array([r.loss for r in results])

        if self.cfg.normalize_weights and weights.sum() > 0:
            # Weighted mean (loss already includes its own weight, so divide
            # back out and recombine on normalized weights for a stable scale).
            raw = np.array([
                (r.loss / r.weight) if r.weight > 0 else 0.0 for r in results
            ])
            batch_loss = float((weights * raw).sum() / weights.sum())
        else:
            batch_loss = float(losses.mean())

        return {
            "loss": batch_loss,
            "mean_weight": float(weights.mean()),
            "mean_pass_rate": float(np.mean([r.pass_rate for r in results])),
            "n_groups": len(results),
            "per_group": results,
        }


# --------------------------------------------------------------------------- #
# Torch hook (only imported when you actually train)
# --------------------------------------------------------------------------- #
def policy_gradient(logp, rewards, pass_rate, cfg: MGPOConfig):
    """Return a torch scalar loss for one group. Requires torch at call time.

    `logp`: tensor [G] of summed completion log-probs (requires grad).
    `rewards`: tensor [G] verifier scores. `pass_rate`: python float for the
    group (precomputed so the weight is a constant multiplier).
    """
    import torch  # local import keeps numpy-only paths torch-free

    adv = (rewards - rewards.mean()) / (rewards.std() + cfg.adv_eps)
    w = maxent_weight(pass_rate, cfg.beta, cfg.weight_floor)
    # No importance ratio here (on-policy single step); add it for off-policy.
    loss = -(adv * logp).mean()
    return w * loss
