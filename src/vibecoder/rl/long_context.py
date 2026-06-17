"""Component 7 — Single 64k long-context RL (no progressive expansion).

Conventional wisdom is to ramp context length during RL (8k -> 16k -> 32k ...).
The report found that *hurt this model*: early-stage truncation chopped off the
tail of long reasoning chains, and the policy learned to stop thinking early — a
habit that didn't recover when the window later grew.

The fix is structural, not algorithmic: run RL at the **full 64k context from
step 0** and *never* truncate a reasoning trace mid-thought. This module is the
config + the guardrails that enforce that invariant.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..types import Trajectory


@dataclass
class LongContextRLConfig:
    context_length: int = 65536        # fixed 64k for the entire RL run
    progressive_expansion: bool = False  # intentionally OFF
    max_completion_tokens: int = 49152   # leave room for the prompt
    # If a rollout would exceed the window, we DROP it rather than truncate,
    # so we never train on a thought that was cut off mid-sentence.
    drop_on_overflow: bool = True

    def __post_init__(self):
        if self.progressive_expansion:
            raise ValueError(
                "Progressive context expansion is disabled by design: early "
                "truncation damages long-thinking behavior for this model. "
                "Use a single fixed 64k window."
            )
        if self.max_completion_tokens >= self.context_length:
            raise ValueError("max_completion_tokens must leave room for the prompt")


def enforce_no_truncation(
    trajectories: list[Trajectory],
    cfg: LongContextRLConfig,
) -> tuple[list[Trajectory], int]:
    """Keep only rollouts that fit the window untruncated.

    Returns (kept, n_dropped). Dropping (not truncating) overflowing rollouts is
    the whole point: a truncated chain teaches the model to give up early.
    """
    kept, dropped = [], 0
    budget = cfg.max_completion_tokens
    for t in trajectories:
        if t.num_tokens <= budget:
            kept.append(t)
        elif cfg.drop_on_overflow:
            dropped += 1
        else:
            raise ValueError(
                f"rollout {t.sample_id} exceeds {budget} tokens; refusing to "
                f"truncate (would corrupt long-thinking)."
            )
    return kept, dropped
