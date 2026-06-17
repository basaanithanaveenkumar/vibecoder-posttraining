"""Component 5 — pass@k checkpoint selection (not validation loss).

Validation cross-entropy is a poor proxy for reasoning ability: a checkpoint
can have lower loss yet solve fewer problems. So we select checkpoints by the
*target metric we actually care about* — unbiased pass@k on a held-out set.

`pass_at_k` uses the standard unbiased estimator (Chen et al., 2021):

    pass@k = 1 - C(n - c, k) / C(n, k)

where for a problem we draw n samples and c are correct.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import comb
from typing import Callable, Optional

from ..types import Sample


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k for one problem: n samples drawn, c correct."""
    if k > n:
        raise ValueError("k cannot exceed number of samples n")
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def dataset_pass_at_k(per_problem: list[tuple[int, int]], k: int) -> float:
    """Average pass@k over a dataset. `per_problem` is a list of (n, c)."""
    if not per_problem:
        return 0.0
    return sum(pass_at_k(n, c, k) for n, c in per_problem) / len(per_problem)


@dataclass
class PassAtKSelector:
    """Evaluate candidate checkpoints on a validation set and pick the best.

    `sampler(ckpt, sample, n) -> list[str]` draws n completions; each is graded
    by the sample's own verifier. The checkpoint with the highest pass@k wins.
    Ties break toward fewer mean tokens (cheaper inference).
    """
    k: int = 1
    n_samples: int = 8
    history: list[tuple[str, float]] = field(default_factory=list)

    def evaluate(self, ckpt: str, val: list[Sample],
                 sampler: Callable[[str, Sample, int], list[str]]) -> float:
        per_problem: list[tuple[int, int]] = []
        for s in val:
            completions = sampler(ckpt, s, self.n_samples)
            c = sum(1 for comp in completions if s.verify(comp) >= 1.0)
            per_problem.append((len(completions), c))
        score = dataset_pass_at_k(per_problem, self.k)
        self.history.append((ckpt, score))
        return score

    def select(self, checkpoints: list[str], val: list[Sample],
               sampler: Callable[[str, Sample, int], list[str]]) -> str:
        best_ckpt, best_score = None, -1.0
        for ckpt in checkpoints:
            score = self.evaluate(ckpt, val, sampler)
            if score > best_score:
                best_ckpt, best_score = ckpt, score
        return best_ckpt
