"""Component 4 — Two-stage SFT.

Stage A (broad): train on the full curated mixture to install general
instruction-following and formatting at moderate reasoning length.

Stage B (hard / long-reasoning): continue training on a smaller, harder subset
of *long* correct trajectories. Doing this second — after the broad warmup —
teaches sustained long-thinking without destabilizing the base.

The trainer here is a thin, framework-agnostic loop. Plug a real `train_fn`
(HF Trainer / a custom torch loop) via `SFTStageConfig.train_fn`; the default
is a dry-run that just reports what *would* be trained, so the pipeline runs
without a GPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from ..types import Trajectory


def length_of(t: Trajectory) -> int:
    return t.num_tokens


@dataclass
class SFTStageConfig:
    name: str
    epochs: int = 1
    lr: float = 1e-5
    max_seq_len: int = 8192
    # Real training hook: (examples, config) -> path to checkpoint.
    train_fn: Optional[Callable[[list[Trajectory], "SFTStageConfig"], str]] = None


@dataclass
class TwoStageSFT:
    base_model: str
    stage_a: SFTStageConfig = field(
        default_factory=lambda: SFTStageConfig("broad", epochs=2, max_seq_len=8192))
    stage_b: SFTStageConfig = field(
        default_factory=lambda: SFTStageConfig("hard_long", epochs=1, max_seq_len=32768))
    # Stage B selection knobs
    hard_quantile: float = 0.7     # keep the longest 30% of correct traj.
    min_long_tokens: int = 2048

    def select_hard_long(self, data: list[Trajectory]) -> list[Trajectory]:
        """Stage-B subset: correct *and* long reasoning traces."""
        correct = [t for t in data if t.correct]
        if not correct:
            return []
        lengths = sorted(length_of(t) for t in correct)
        cut = lengths[min(len(lengths) - 1, int(self.hard_quantile * len(lengths)))]
        threshold = max(cut, self.min_long_tokens)
        return [t for t in correct if length_of(t) >= threshold]

    def run(self, data: list[Trajectory]) -> dict:
        """Run stage A on all correct data, then stage B on the hard subset."""
        stage_a_data = [t for t in data if t.correct]
        ckpt_a = self._train(self.stage_a, stage_a_data, init=self.base_model)

        stage_b_data = self.select_hard_long(data)
        ckpt_b = self._train(self.stage_b, stage_b_data, init=ckpt_a)

        return {
            "stage_a": {"n": len(stage_a_data), "ckpt": ckpt_a},
            "stage_b": {"n": len(stage_b_data), "ckpt": ckpt_b},
            "final": ckpt_b,
        }

    def _train(self, cfg: SFTStageConfig, data: list[Trajectory], init: str) -> str:
        if cfg.train_fn is not None:
            return cfg.train_fn(data, cfg)
        # Dry-run: report intent, return a synthetic checkpoint id.
        return f"ckpt://{init}::sft-{cfg.name}::n={len(data)}::ep={cfg.epochs}"
