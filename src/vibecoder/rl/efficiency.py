"""Component 9 — Efficiency stage: reward shorter *correct* trajectories.

Run only *after* accuracy has been optimized. The goal is to cut wasted tokens
without losing accuracy, so the reward is gated hard on correctness:

  * A wrong answer gets reward 0 regardless of length — we never trade accuracy
    for brevity.
  * Among correct answers, shorter ones get a bonus. The bonus is computed
    *relative to the group* (other correct completions of the same prompt) so
    the pressure adapts to each problem's intrinsic difficulty.

This keeps the model on the accuracy frontier while sliding it toward fewer
tokens — the "make it efficient without degradation" stage.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..types import Trajectory


@dataclass
class EfficiencyConfig:
    length_bonus_coef: float = 0.2     # max bonus added to a correct, short answer
    min_correct_for_pressure: int = 2  # need a few correct samples to compare
    hard_floor_wrong: bool = True      # wrong answers always score 0


def efficiency_reward(trajectories: Sequence[Trajectory],
                      cfg: EfficiencyConfig = EfficiencyConfig()) -> list[float]:
    """Return shaped rewards for a group of completions of one prompt.

    Correctness is preserved as the base reward (1.0 vs 0.0); correct answers
    additionally receive a length bonus in [0, coef], largest for the shortest
    correct answer in the group.
    """
    correct = [t for t in trajectories if t.correct]
    rewards: list[float] = []

    if len(correct) < cfg.min_correct_for_pressure:
        # Not enough correct samples to judge relative brevity; just pass
        # correctness through so we never penalize on thin evidence.
        return [1.0 if t.correct else 0.0 for t in trajectories]

    lengths = [t.num_tokens for t in correct]
    lo, hi = min(lengths), max(lengths)
    span = max(hi - lo, 1)

    for t in trajectories:
        if not t.correct:
            rewards.append(0.0)
            continue
        # normalized brevity in [0, 1]; 1.0 == shortest correct in the group
        brevity = (hi - t.num_tokens) / span
        rewards.append(1.0 + cfg.length_bonus_coef * brevity)
    return rewards


def mean_tokens_correct(trajectories: Sequence[Trajectory]) -> float:
    """Diagnostic: average length of correct answers (watch it go down)."""
    correct = [t.num_tokens for t in trajectories if t.correct]
    return sum(correct) / len(correct) if correct else 0.0
