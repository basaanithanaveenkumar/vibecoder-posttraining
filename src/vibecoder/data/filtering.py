"""Component 3 — Filtering, filtering, filtering.

The report's blunt thesis: aggressive, multi-stage filtering is where a lot of
the quality comes from. We implement a composable pipeline of filters and the
specific filters that matter most:

  * verifier-credibility   — drop samples whose own reference can't be verified
  * dedup                  — near-exact dedup of prompts
  * majority-vote          — keep paths consistent with the verified answer
  * difficulty-band        — keep prompts that are neither trivial nor hopeless
                             (the same "Goldilocks" idea MGPO later exploits)
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Callable

from ..types import Sample, Trajectory


SampleFilter = Callable[[list[Sample]], list[Sample]]


@dataclass
class FilterPipeline:
    """Apply an ordered list of filters, recording how many survive each step."""
    filters: list[SampleFilter] = field(default_factory=list)
    stats: list[tuple[str, int]] = field(default_factory=list)

    def add(self, f: SampleFilter, name: str | None = None) -> "FilterPipeline":
        f.__dict__["_name"] = name or getattr(f, "__name__", "filter")
        self.filters.append(f)
        return self

    def run(self, samples: list[Sample]) -> list[Sample]:
        self.stats = [("input", len(samples))]
        cur = samples
        for f in self.filters:
            cur = f(cur)
            self.stats.append((f.__dict__.get("_name", "filter"), len(cur)))
        return cur

    def report(self) -> str:
        return " -> ".join(f"{name}:{n}" for name, n in self.stats)


# --------------------------------------------------------------------------- #
# Individual filters
# --------------------------------------------------------------------------- #
def credible_only(get_teacher_solution: Callable[[Sample], str]) -> SampleFilter:
    """Keep samples whose teacher/reference solution passes its own verifier."""
    def _f(samples: list[Sample]) -> list[Sample]:
        kept = []
        for s in samples:
            sol = s.reference or get_teacher_solution(s)
            if sol is not None and s.verify(sol) >= 1.0:
                kept.append(s)
        return kept
    _f.__name__ = "credible"
    return _f


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def dedup(samples: list[Sample]) -> list[Sample]:
    """Drop prompts that are exact duplicates after whitespace normalization."""
    seen: set[str] = set()
    kept: list[Sample] = []
    for s in samples:
        h = hashlib.sha1(_normalize(s.prompt).encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            kept.append(s)
    return kept


def difficulty_band(pass_rate_of: Callable[[Sample], float],
                    lo: float = 0.1, hi: float = 0.9) -> SampleFilter:
    """Keep prompts whose current pass rate sits in (lo, hi).

    Too-easy (pass rate ~1) and impossible (pass rate ~0) prompts carry little
    learning signal. This is the data-side analogue of MGPO's reweighting.
    """
    def _f(samples: list[Sample]) -> list[Sample]:
        return [s for s in samples if lo < pass_rate_of(s) < hi]
    _f.__name__ = "difficulty_band"
    return _f


def majority_vote_consistency(trajectories: list[Trajectory],
                              min_agreement: float = 0.5) -> bool:
    """Self-consistency gate: do enough paths agree on the verified answer?

    Used when curating SFT targets from multi-path samples — keep a (prompt,
    answer) pair only if a majority of sampled paths land on the same correct
    answer, which filters out lucky one-off correct guesses.
    """
    if not trajectories:
        return False
    correct = sum(t.correct for t in trajectories)
    return (correct / len(trajectories)) >= min_agreement


def min_length(min_chars: int = 16) -> SampleFilter:
    """Drop degenerate empty/near-empty prompts."""
    def _f(samples: list[Sample]) -> list[Sample]:
        return [s for s in samples if len(s.prompt.strip()) >= min_chars]
    _f.__name__ = "min_length"
    return _f
