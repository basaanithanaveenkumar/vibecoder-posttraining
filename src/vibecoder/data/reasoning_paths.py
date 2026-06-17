"""Component 2 — Multiple reasoning paths per answer.

For each prompt we sample K independent chains-of-thought from a teacher policy.
Diversity matters more than raw count: multiple credible derivations of the
*same verified answer* give SFT a richer view of "how to think", and the spread
of correctness across paths is the difficulty signal that MGPO later exploits.

This module is sampler-agnostic. Pass any `policy(prompt, n) -> list[str]`
callable (a local HF model, a vLLM endpoint, an API client). A deterministic
mock is provided for tests/demo.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from ..types import Sample, Trajectory


class Policy(Protocol):
    def __call__(self, prompt: str, n: int) -> list[str]: ...


@dataclass
class MultiPathConfig:
    k: int = 8                  # paths per prompt
    temperature: float = 0.8    # passed through to real samplers
    max_tokens: int = 4096
    dedup_paths: bool = True    # drop exact-duplicate completions


def sample_reasoning_paths(
    sample: Sample,
    policy: Policy,
    config: MultiPathConfig = MultiPathConfig(),
) -> list[Trajectory]:
    """Sample K reasoning paths and attach verifier rewards to each."""
    completions = policy(sample.prompt, config.k)
    if config.dedup_paths:
        seen, unique = set(), []
        for c in completions:
            if c not in seen:
                seen.add(c)
                unique.append(c)
        completions = unique

    trajectories: list[Trajectory] = []
    for c in completions:
        reward = sample.verify(c)
        trajectories.append(
            Trajectory(
                sample_id=sample.id,
                prompt=sample.prompt,
                completion=c,
                num_tokens=_approx_tokens(c),
                reward=reward,
                correct=reward >= 1.0,
            )
        )
    return trajectories


def pass_rate(trajectories: list[Trajectory]) -> float:
    """Fraction of paths that fully solved the prompt (the difficulty signal)."""
    if not trajectories:
        return 0.0
    return sum(t.correct for t in trajectories) / len(trajectories)


def best_of_n(trajectories: list[Trajectory]) -> Trajectory | None:
    """Highest-reward path (used to mine SFT targets from RL rollouts)."""
    return max(trajectories, key=lambda t: t.reward, default=None)


def _approx_tokens(text: str) -> int:
    # ~4 chars/token heuristic; real code uses the model tokenizer.
    return max(1, len(text) // 4)


# --------------------------------------------------------------------------- #
# Mock policy for tests / demo
# --------------------------------------------------------------------------- #
def mock_policy(correct_solution: Callable[[], str], correct_prob: float = 0.5,
                seed: int = 0) -> Policy:
    """Build a fake policy that returns the correct solution with some prob."""
    import random
    rng = random.Random(seed)

    def policy(prompt: str, n: int) -> list[str]:
        out = []
        for _ in range(n):
            if rng.random() < correct_prob:
                out.append(correct_solution())
            else:
                out.append("I think the answer is \\boxed{-999}.")
        return out

    return policy
