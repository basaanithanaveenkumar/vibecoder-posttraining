"""Component 1 — High-signal synthetic data.

The principle from the report: don't generate free-floating Q&A. Generate data
that comes with a *credible verifier attached*:

  * math problems paired with a checkable final answer, and
  * code problems paired with executable unit tests.

A sample is only "high signal" if we can later prove a completion right or
wrong. This module builds such samples and wires up their verifiers. The actual
problem text would normally come from a strong teacher model; here we expose the
construction API and a tiny built-in generator so the pipeline is runnable.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Optional

from ..types import Domain, Sample
from .code_exec import run_unit_tests
from .verify_math import extract_final_answer, numeric_match


# --------------------------------------------------------------------------- #
# Verifier factories
# --------------------------------------------------------------------------- #
def _math_verifier(gold_answer: str):
    """Return a verifier that checks the model's boxed/final answer."""
    def verify(completion: str) -> float:
        pred = extract_final_answer(completion)
        if pred is None:
            return 0.0
        return 1.0 if numeric_match(pred, gold_answer) else 0.0
    return verify


def _code_verifier(tests: list[str], entry_point: Optional[str] = None):
    """Return a verifier that runs the completion against unit tests."""
    def verify(completion: str) -> float:
        code = _extract_code_block(completion) or completion
        result = run_unit_tests(code, tests, entry_point=entry_point)
        if result.total == 0:
            return 0.0
        # Partial credit by fraction of tests passed keeps the RL signal dense.
        return result.passed / result.total
    return verify


def _extract_code_block(text: str) -> Optional[str]:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return m.group(1) if m else None


# --------------------------------------------------------------------------- #
# Sample builders
# --------------------------------------------------------------------------- #
def make_math_sample(id: str, prompt: str, answer: str,
                     reference: Optional[str] = None) -> Sample:
    """Build a math sample whose verifier checks the final numeric answer."""
    return Sample(
        id=id,
        domain=Domain.MATH,
        prompt=prompt,
        answer=answer,
        reference=reference,
        verifier=_math_verifier(answer),
    )


def make_code_sample(id: str, prompt: str, tests: list[str],
                     entry_point: Optional[str] = None,
                     reference: Optional[str] = None) -> Sample:
    """Build a code sample whose verifier runs the provided unit tests."""
    return Sample(
        id=id,
        domain=Domain.CODE,
        prompt=prompt,
        tests=tests,
        reference=reference,
        verifier=_code_verifier(tests, entry_point=entry_point),
        metadata={"entry_point": entry_point},
    )


# --------------------------------------------------------------------------- #
# Tiny built-in generator (so the demo has real, verifiable data)
# --------------------------------------------------------------------------- #
@dataclass
class SyntheticGenerator:
    """Procedurally emits *verifiable* math/code problems.

    Stands in for a strong teacher model. The point is that every emitted
    sample carries a working verifier, so downstream filtering/RL has ground
    truth to lean on.
    """
    seed: int = 0

    def __post_init__(self):
        import random
        self._rng = random.Random(self.seed)

    def math_batch(self, n: int) -> list[Sample]:
        out: list[Sample] = []
        for i in range(n):
            a = self._rng.randint(2, 40)
            b = self._rng.randint(2, 40)
            op = self._rng.choice(["+", "*", "-"])
            ans = {"+": a + b, "*": a * b, "-": a - b}[op]
            prompt = (
                f"Compute {a} {op} {b}. Think step by step and put your final "
                f"answer in \\boxed{{}}."
            )
            out.append(make_math_sample(f"math-{self.seed}-{i}", prompt, str(ans)))
        return out

    def code_batch(self, n: int) -> list[Sample]:
        out: list[Sample] = []
        for i in range(n):
            k = self._rng.randint(2, 9)
            prompt = (
                f"Write a Python function `multiples(n)` that returns the list "
                f"of the first n positive multiples of {k}."
            )
            tests = [
                f"assert multiples(1) == [{k}]",
                f"assert multiples(3) == {[k * j for j in range(1, 4)]}",
                f"assert multiples(0) == []",
            ]
            out.append(make_code_sample(
                f"code-{self.seed}-{i}", prompt, tests, entry_point="multiples"))
        return out

    def mixed(self, n_math: int, n_code: int) -> list[Sample]:
        return self.math_batch(n_math) + self.code_batch(n_code)


def credibility_score(sample: Sample, teacher_solution: str) -> float:
    """Score how 'credible' a synthetic solution is.

    High-signal data needs the teacher's own solution to *pass its own
    verifier*. A problem whose reference solution can't be verified is noise and
    should be dropped (see filtering.py).
    """
    return sample.verify(teacher_solution)
