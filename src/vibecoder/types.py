"""Shared dataclasses used across the pipeline.

Kept dependency-free (stdlib only) so every stage can import them without
pulling in torch.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional


class Domain(str, Enum):
    MATH = "math"
    CODE = "code"
    STEM = "stem"
    INSTRUCT = "instruct"


@dataclass
class Sample:
    """A single training prompt with everything needed to verify an answer.

    `verifier` is the ground-truth check that makes RLVR possible: given a
    model completion it returns True/False (or a score in [0, 1]). For math
    that's a numeric/symbolic match; for code it's running unit tests.
    """
    id: str
    domain: Domain
    prompt: str
    reference: Optional[str] = None           # gold solution, if available
    tests: list[str] = field(default_factory=list)  # code: unit tests
    answer: Optional[str] = None              # math: canonical final answer
    verifier: Optional[Callable[[str], float]] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def verify(self, completion: str) -> float:
        """Return a reward in [0, 1] for a completion. 0 if no verifier."""
        if self.verifier is None:
            return 0.0
        return float(self.verifier(completion))


@dataclass
class Trajectory:
    """A sampled reasoning path for a prompt."""
    sample_id: str
    prompt: str
    completion: str
    num_tokens: int
    reward: float = 0.0
    logprob: float = 0.0          # sum logprob under the sampling policy
    correct: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RewardBreakdown:
    """Itemized reward so each shaping term stays auditable."""
    correctness: float = 0.0
    length_bonus: float = 0.0
    format_bonus: float = 0.0
    rubric: float = 0.0

    @property
    def total(self) -> float:
        return self.correctness + self.length_bonus + self.format_bonus + self.rubric
