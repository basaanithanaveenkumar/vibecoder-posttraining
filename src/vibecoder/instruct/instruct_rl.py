"""Component 11 — Instruct RL (rule-based validators + rubric reward models).

The final stage improves instruction-following *without* eroding the reasoning
gains from earlier RL. Two complementary reward sources:

  * Rule-based validators — deterministic, cheap checks for objectively
    verifiable constraints: "answer in JSON", "<= 100 words", "must contain a
    code block", "no markdown". These give a crisp, gameable-resistant signal.

  * Rubric-based reward model — for subjective qualities (helpfulness, tone,
    completeness) a learned RM scores against an explicit rubric. We keep its
    weight modest and *gate updates on the rule validators* so the model can't
    win reward by satisfying the RM while violating hard constraints.

To preserve reasoning, the combined reward keeps a small correctness/consistency
term and (optionally) a KL anchor to the pre-instruct policy.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from ..types import RewardBreakdown


# --------------------------------------------------------------------------- #
# Rule-based validators
# --------------------------------------------------------------------------- #
@dataclass
class RuleValidator:
    """A library of deterministic constraint checks.

    Each check returns True/False; `score` returns the fraction satisfied so
    partial compliance still gives a gradient.
    """
    checks: dict[str, Callable[[str], bool]] = field(default_factory=dict)

    def add(self, name: str, fn: Callable[[str], bool]) -> "RuleValidator":
        self.checks[name] = fn
        return self

    def score(self, text: str) -> float:
        if not self.checks:
            return 1.0
        passed = sum(1 for fn in self.checks.values() if _safe(fn, text))
        return passed / len(self.checks)

    def failures(self, text: str) -> list[str]:
        return [name for name, fn in self.checks.items() if not _safe(fn, text)]


def _safe(fn: Callable[[str], bool], text: str) -> bool:
    try:
        return bool(fn(text))
    except Exception:
        return False


# Common ready-made constraints ------------------------------------------------
def is_valid_json(text: str) -> bool:
    block = _strip_code_fence(text)
    try:
        json.loads(block)
        return True
    except Exception:
        return False


def max_words(n: int) -> Callable[[str], bool]:
    return lambda t: len(t.split()) <= n


def must_contain_code_block(text: str) -> bool:
    return bool(re.search(r"```.*?```", text, re.DOTALL))


def no_markdown(text: str) -> bool:
    return not re.search(r"[*_`#]", text)


def _strip_code_fence(text: str) -> str:
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL)
    return m.group(1) if m else text.strip()


# --------------------------------------------------------------------------- #
# Rubric-based reward model
# --------------------------------------------------------------------------- #
@dataclass
class RubricRewardModel:
    """Wraps a learned RM that scores a response against rubric criteria.

    `score_fn(prompt, response, rubric) -> float in [0, 1]` is your RM call
    (a model forward pass / API). A heuristic default is provided for the demo.
    """
    rubric: list[str]
    score_fn: Optional[Callable[[str, str, list[str]], float]] = None

    def score(self, prompt: str, response: str) -> float:
        if self.score_fn is not None:
            return float(self.score_fn(prompt, response, self.rubric))
        return self._heuristic(prompt, response)

    def _heuristic(self, prompt: str, response: str) -> float:
        # Stand-in: rewards on-topic, non-empty, appropriately detailed answers.
        if not response.strip():
            return 0.0
        overlap = _keyword_overlap(prompt, response)
        length_ok = 1.0 if 20 <= len(response.split()) <= 600 else 0.5
        return 0.5 * overlap + 0.5 * length_ok


def _keyword_overlap(a: str, b: str) -> float:
    aw = {w.lower() for w in re.findall(r"[a-zA-Z]{4,}", a)}
    bw = {w.lower() for w in re.findall(r"[a-zA-Z]{4,}", b)}
    if not aw:
        return 1.0
    return len(aw & bw) / len(aw)


# --------------------------------------------------------------------------- #
# Reward combination + training wrapper
# --------------------------------------------------------------------------- #
@dataclass
class InstructRLConfig:
    rule_weight: float = 1.0
    rubric_weight: float = 0.5
    reasoning_weight: float = 0.3      # preserve earlier reasoning gains
    gate_rubric_on_rules: bool = True  # rubric only counts if hard rules pass
    rule_gate_threshold: float = 1.0   # all rules must pass to unlock rubric


def combine_rewards(
    response: str,
    validator: RuleValidator,
    rubric_rm: RubricRewardModel,
    prompt: str,
    reasoning_score: float = 0.0,
    cfg: InstructRLConfig = InstructRLConfig(),
) -> RewardBreakdown:
    """Blend rule, rubric, and reasoning signals into one auditable reward."""
    rule = validator.score(response)
    rubric = rubric_rm.score(prompt, response)

    if cfg.gate_rubric_on_rules and rule < cfg.rule_gate_threshold:
        # Don't let the RM be gamed while hard constraints are violated.
        rubric = 0.0

    return RewardBreakdown(
        correctness=cfg.reasoning_weight * reasoning_score,
        format_bonus=cfg.rule_weight * rule,
        rubric=cfg.rubric_weight * rubric,
    )


@dataclass
class InstructRL:
    """Thin orchestrator: reuse MGPO with the instruct reward as the verifier."""
    validator: RuleValidator
    rubric_rm: RubricRewardModel
    config: InstructRLConfig = field(default_factory=InstructRLConfig)

    def reward(self, prompt: str, response: str, reasoning_score: float = 0.0) -> float:
        return combine_rewards(
            response, self.validator, self.rubric_rm, prompt,
            reasoning_score, self.config,
        ).total
