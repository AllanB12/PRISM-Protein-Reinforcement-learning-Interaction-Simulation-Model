"""Check that numbers in an answer come from the data the model looked up.

A number in the answer is "grounded" if it matches a number from the tool results (or the
user's own messages) after rounding to the precision it was written with, e.g. "0.021"
matches 0.02134. Percentages are also checked as fractions ("25%" matches 0.25).
"""

from __future__ import annotations

import re

# A number not glued to letters, so names like "md17" or "Ac-Ala3" are not checked.
_NUMBER = re.compile(r"(?<![\w.])[-−]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w])(\s*%)?")
_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.M)  # "1. " at the start of a Markdown list item
ALWAYS_OK = {0.0, 1.0}  # "0 unsafe steps", "1 run" read naturally and can't mislead much


def numbers_in(text: str) -> list[float]:
    return [_to_float(m.group(0).replace("%", "").strip()) for m in _NUMBER.finditer(text)]


def ungrounded_numbers(answer: str, sources: list[str]) -> list[str]:
    """Numbers written in the answer that don't match any number in the sources."""
    known = {n for s in sources for n in numbers_in(s)}
    problems = []
    for m in _NUMBER.finditer(_LIST_MARKER.sub(" ", answer)):
        raw = m.group(0).strip()
        value = _to_float(raw.replace("%", "").strip())
        if value in ALWAYS_OK or _matches(raw, value, known):
            continue
        problems.append(raw)
    return list(dict.fromkeys(problems))


def _matches(raw: str, value: float, known: set[float]) -> bool:
    digits = raw.replace("%", "").strip()
    mantissa = re.split(r"[eE]", digits)[0]
    decimals = len(mantissa.split(".", 1)[1]) if "." in mantissa else 0
    exponent = int(re.split(r"[eE]", digits)[1]) if re.search(r"[eE]", digits) else 0
    tolerance = 0.5 * 10 ** (exponent - decimals) + 1e-12
    candidates = [(value, tolerance)]
    if raw.endswith("%"):  # "25%" may be written for a stored fraction of 0.25
        candidates.append((value / 100, tolerance / 100))
    # The sign may differ: "a reward of -3.2" vs "a penalty of 3.2".
    return any(abs(abs(c) - abs(k)) <= tol for k in known for c, tol in candidates)


def _to_float(raw: str) -> float:
    return float(raw.replace("−", "-").replace(",", ""))
