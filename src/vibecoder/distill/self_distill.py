"""Component 10 — Offline self-distillation into one unified student.

After RL we have three specialist checkpoints: Math-RL, Code-RL, STEM-RL. Rather
than serve three models (or hope a single RL run covers all domains), we:

  1. Collect rollouts from each specialist on its own domain.
  2. Keep only *verified* trajectories (verifier reward == 1.0), then filter
     again for quality (dedup, length sanity, self-consistency).
  3. SFT a *single* student (usually re-init from the best SFT base) on the
     pooled, balanced, verified set — "offline" because the data is collected
     once and reused, not generated on-policy.

The result is one model that inherits all three specialists' skills. This is
plain SFT on self-generated, verifier-approved data — cheap and stable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from ..types import Domain, Trajectory


def collect_verified(trajectories: list[Trajectory],
                     min_reward: float = 1.0) -> list[Trajectory]:
    """Keep only trajectories the verifier fully approved."""
    return [t for t in trajectories if t.reward >= min_reward]


@dataclass
class DistillConfig:
    per_domain_cap: int = 50_000      # balance domains so none dominates
    max_tokens: int = 65536
    dedup: bool = True
    epochs: int = 2
    # (examples, cfg) -> student checkpoint id. Default: dry-run.
    train_fn: Optional[Callable[[list[Trajectory], "DistillConfig"], str]] = None


@dataclass
class SelfDistiller:
    student_init: str                 # usually the best SFT checkpoint
    config: DistillConfig = field(default_factory=DistillConfig)

    def build_dataset(
        self, specialist_rollouts: dict[Domain, list[Trajectory]]
    ) -> list[Trajectory]:
        """Filter + balance verified rollouts across domains."""
        pooled: list[Trajectory] = []
        for domain, rollouts in specialist_rollouts.items():
            verified = collect_verified(rollouts)
            verified = [t for t in verified if t.num_tokens <= self.config.max_tokens]
            if self.config.dedup:
                verified = _dedup_completions(verified)
            # balance: cap each domain so the student isn't skewed
            verified.sort(key=lambda t: t.reward, reverse=True)
            pooled.extend(verified[: self.config.per_domain_cap])
        return pooled

    def distill(self, specialist_rollouts: dict[Domain, list[Trajectory]]) -> dict:
        data = self.build_dataset(specialist_rollouts)
        if self.config.train_fn is not None:
            ckpt = self.config.train_fn(data, self.config)
        else:
            ckpt = f"ckpt://{self.student_init}::self-distill::n={len(data)}::ep={self.config.epochs}"
        return {"n_examples": len(data), "student": ckpt}


def _dedup_completions(trajectories: list[Trajectory]) -> list[Trajectory]:
    seen: set[tuple[str, str]] = set()
    out: list[Trajectory] = []
    for t in trajectories:
        key = (t.sample_id, t.completion.strip())
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out
