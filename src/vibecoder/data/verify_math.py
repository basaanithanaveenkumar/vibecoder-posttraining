"""Math answer extraction + matching used by math verifiers.

Deliberately small and dependency-free. Real pipelines plug in a CAS (sympy)
for symbolic equivalence; here we cover the common numeric / \\boxed{} cases.
"""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Optional


_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
_FINAL = re.compile(r"(?:final answer|answer)\s*[:=]?\s*([\-0-9.,/]+)", re.IGNORECASE)


def extract_final_answer(text: str) -> Optional[str]:
    """Pull the model's final answer: prefer \\boxed{...}, then 'answer: ...'."""
    boxed = _BOXED.findall(text)
    if boxed:
        return boxed[-1].strip()
    m = _FINAL.search(text)
    if m:
        return m.group(1).strip().rstrip(".")
    # last resort: last number on the last non-empty line
    for line in reversed(text.strip().splitlines()):
        nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", line)
        if nums:
            return nums[-1]
    return None


def _to_number(s: str):
    s = s.replace(",", "").strip()
    try:
        if "/" in s:
            return Fraction(s)
        return Fraction(s) if "." not in s else float(s)
    except (ValueError, ZeroDivisionError):
        return None


def numeric_match(pred: str, gold: str, tol: float = 1e-6) -> bool:
    """True if pred and gold are numerically equal within tolerance."""
    p, g = _to_number(pred), _to_number(gold)
    if p is None or g is None:
        return pred.strip() == gold.strip()
    return abs(float(p) - float(g)) <= tol
