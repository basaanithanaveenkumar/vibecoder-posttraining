"""Component 8 — RL training data order: Math -> Code -> STEM.

The order is not incidental. The report found that running RL on **Math first**,
then **Code**, then **STEM** gave the best overall result. The working
hypothesis: math RL installs clean, verifiable step-by-step reasoning; code RL
then grounds that reasoning in executable feedback; STEM RL generalizes the
habit to broader domains last, when the policy is most stable.

This module sequences RL stages and forbids reordering unless explicitly
overridden, so the intended curriculum is the default.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from ..types import Domain, Sample


@dataclass
class CurriculumStage:
    domain: Domain
    steps: int
    # (model, samples) -> trained model id. Defaults to a dry-run.
    train_fn: Optional[Callable[[str, list[Sample]], str]] = None


# The canonical order from the report.
DEFAULT_ORDER: tuple[Domain, ...] = (Domain.MATH, Domain.CODE, Domain.STEM)


@dataclass
class RLCurriculum:
    stages: list[CurriculumStage] = field(default_factory=list)
    enforce_order: bool = True

    def __post_init__(self):
        if self.enforce_order:
            order = [s.domain for s in self.stages]
            expected = [d for d in DEFAULT_ORDER if d in order]
            if order != expected:
                raise ValueError(
                    f"RL curriculum order {order} != canonical {expected}. "
                    f"Math -> Code -> STEM was found to help overall; pass "
                    f"enforce_order=False to override deliberately."
                )

    def run(self, init_model: str, pools: dict[Domain, list[Sample]]) -> dict:
        """Run each stage in order on its domain pool, chaining checkpoints."""
        model = init_model
        log = []
        for stage in self.stages:
            data = pools.get(stage.domain, [])
            if stage.train_fn is not None:
                model = stage.train_fn(model, data)
            else:
                model = f"ckpt://{model}::rl-{stage.domain.value}::steps={stage.steps}::n={len(data)}"
            log.append({"domain": stage.domain.value, "n": len(data), "ckpt": model})
        return {"final": model, "log": log}

    @classmethod
    def canonical(cls, steps_per_stage: int = 500) -> "RLCurriculum":
        return cls(stages=[CurriculumStage(d, steps_per_stage) for d in DEFAULT_ORDER])
