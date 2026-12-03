"""Answer extraction and normalization for model and gold answers."""

import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Optional, Tuple


def normalize_answer(answer: Optional[str]) -> Optional[str]:
    r"""Normalize a numerical answer for comparison.
    
    Handles common formatting differences:
    - Commas in numbers: 1,200 -> 1200
    - Dollar signs: $42 or \$42 -> 42
    - Markdown bold/code: **42** or `42` -> 42
    - LaTeX wrappers: \\boxed{42} or \\text{42} -> 42
    - Angle brackets: <42> -> 42
    - Trailing dots: 42. -> 42
    - Trailing units: "42 dollars" -> "42", "42 clips" -> "42"
    - Trailing zeros: 42.0 -> 42, 42.00 -> 42
    - Percentage signs: 42% -> 42
    - Handles inf / nan as text without crashing.
    - Does not merge 1/2 with 0.5.
    
    Args:
        answer: Raw answer string.
    
    Returns:
        Normalized answer string, or None if answer is empty/invalid.
    """
    if answer is None:
        return None
    
    text = str(answer).strip()
    if not text:
        return None
    
    # Strip markdown and bracket wrappers: **, `, <>, \$
    text = text.replace("**", "").replace("`", "")
    text = text.replace("\\$", "").replace("$", "")
    text = text.replace("%", "").replace(",", "")
    
    # Strip \boxed{...} and \text{...} wrappers (handling possible nesting)
    while True:
        new_text = re.sub(r'\\(boxed|text)\{([^}]*)\}', r'\2', text)
        if new_text == text:
            break
        text = new_text
    
    # Strip angle brackets < >
    text = text.replace("<", "").replace(">", "").strip()
    
    # Strip trailing dot
    text = text.rstrip(".").strip()
    
    # Strip trailing unit words ("42 clips" -> "42", "5 hours" -> "5", etc.)
    text = re.sub(r'(?<=\d)\s+[a-zA-Z/]+(?:\s+[a-zA-Z/]+)*\.?$', '', text)
    text = text.rstrip(".").strip()
    
    if not text:
        return None
    
    # Check for inf / nan text
    lower = text.lower()
    if lower in ("inf", "+inf", "infinity", "+infinity"):
        return "inf"
    if lower in ("-inf", "-infinity"):
        return "-inf"
    if lower == "nan":
        return "nan"
    
    # Try Decimal parsing
    try:
        d = Decimal(text)
        if d.is_infinite():
            return "-inf" if d < 0 else "inf"
        if d.is_nan():
            return "nan"
        if d == d.to_integral():
            return str(int(d))
        else:
            s = f"{d:f}".rstrip("0").rstrip(".")
            return s
    except (InvalidOperation, ValueError):
        # Don't crash on unparseable / fractions like "1/2"
        return text if text else None


def _unwrap_brace_commands(text: str, commands: Tuple[str, ...]) -> str:
    """Unwrap brace-balanced LaTeX wrapper commands like \\boxed{...} or \\text{...}."""
    while True:
        changed = False
        for cmd in commands:
            prefix = f"\\{cmd}{{"
            if text.startswith(prefix) and text.endswith("}"):
                depth = 0
                balanced_end = -1
                for i in range(len(prefix) - 1, len(text)):
                    if text[i] == "{":
                        depth += 1
                    elif text[i] == "}":
                        depth -= 1
                        if depth == 0:
                            balanced_end = i
                            break
                if balanced_end == len(text) - 1:
                    text = text[len(prefix):-1].strip()
                    changed = True
                    break
        if not changed:
            break
    return text


def normalize_math_answer(answer: Optional[str]) -> Optional[str]:
    """Normalize a competition-math / LaTeX answer without corrupting tuples or expressions."""
    if answer is None:
        return None

    text = str(answer).strip()
    if not text:
        return None

    text = text.replace("**", "").replace("`", "")
    text = text.replace("\\$", "").replace("$", "").strip()
    text = text.replace("\\%", "").replace("%", "").strip()

    # Unwrap outer LaTeX wrappers (brace-balanced for nested \boxed{\frac{1}{2}}).
    text = _unwrap_brace_commands(text, ("boxed", "text", "mathrm", "textbf", "mathbf"))
    text = re.sub(r'\\(text|mathrm|textbf|mathbf)\{([^{}]*)\}', r'\2', text)

    # Remove sizing/spacing LaTeX tokens while keeping expression structure intact.
    text = re.sub(r'\\(left|right)\b', '', text)
    text = re.sub(r'\\[,;:!]', '', text)
    text = re.sub(r'\\q?quad\b', ' ', text)
    text = re.sub(r'\\(dfrac|tfrac|cfrac)\b', r'\\frac', text)
    text = text.replace(r'\cdot', '*').replace(r'\times', '*').replace(r'\div', '/')
    text = re.sub(r'\^\{\\circ\}|\^\\circ', '', text)

    # Expand single-character shorthand LaTeX: \frac12 -> \frac{1}{2}, \sqrt2 -> \sqrt{2}
    text = re.sub(r'\\frac([0-9a-zA-Z])([0-9a-zA-Z])', r'\\frac{\1}{\2}', text)
    text = re.sub(r'\\sqrt([0-9a-zA-Z])', r'\\sqrt{\1}', text)

    # Collapse whitespace cleanly without dropping commas inside tuples/intervals.
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\s*([()\[\],=+\-*/^])\s*', r'\1', text)
    text = re.sub(r'\\frac\s+', r'\\frac', text)
    text = text.rstrip('.').strip()

    if not text:
        return None

    # Strip thousands commas ONLY on standalone numeric literals (preserve tuples like (3,5)).
    if re.fullmatch(r'[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?', text):
        text = text.replace(',', '')

    lower = text.lower()
    if lower in ("inf", "+inf", "infinity", "+infinity", r"\infty", r"+\infty"):
        return "inf"
    if lower in ("-inf", "-infinity", r"-\infty"):
        return "-inf"
    if lower == "nan":
        return "nan"

    try:
        d = Decimal(text)
        if d.is_infinite():
            return "-inf" if d < 0 else "inf"
        if d.is_nan():
            return "nan"
        if d == d.to_integral():
            return str(int(d))
        return f"{d:f}".rstrip("0").rstrip(".")
    except (InvalidOperation, ValueError):
        return text


def _to_exact_fraction(norm_text: str) -> Optional[Fraction]:
    """Convert normalized numbers, plain a/b fractions, or \\frac{a}{b} to Fraction."""
    m = re.fullmatch(r'([+-]?)\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}', norm_text)
    if m:
        sign = -1 if m.group(1) == '-' else 1
        num, den = int(m.group(2)), int(m.group(3))
        if den != 0:
            return Fraction(sign * num, den)
        return None
    if re.fullmatch(r'[+-]?\d+(?:/\d+|\.\d+)?', norm_text):
        try:
            return Fraction(norm_text)
        except (ValueError, ZeroDivisionError):
            return None
    return None


def normalize_for_mode(answer: Optional[str], mode: str = "numeric") -> Optional[str]:
    """Dispatch normalization according to benchmark ``answer_mode`` ('numeric' or 'math')."""
    if mode == "math":
        return normalize_math_answer(answer)
    return normalize_answer(answer)


def extract_model_answer(response: str, mode: str = "numeric") -> Tuple[Optional[str], str]:
    """Extract the final answer from a model response.

    Tries multiple extraction methods in order of preference:
    1. FINAL_ANSWER: <answer> (including **FINAL_ANSWER:** and FINAL_ANSWER**:)
    2. FINAL ANSWER: <answer> (without underscore)
    3. #### <answer> (GSM8K format)
    4. \\boxed{<answer>} (LaTeX format)

    Uses the LAST match per method and skips placeholder "<answer>".
    """
    if not response or not str(response).strip():
        return None, "unparseable"

    text = str(response).strip()
    patterns = [
        ("FINAL_ANSWER", r'\*{0,2}FINAL_ANSWER\*{0,2}:\*{0,2}\s*(.+?)(?:\n|$)', re.IGNORECASE),
        ("FINAL_ANSWER_SPACE", r'\*{0,2}FINAL\s+ANSWER\*{0,2}:\*{0,2}\s*(.+?)(?:\n|$)', re.IGNORECASE),
        ("HASH_MARKER", r'####\s*(.+?)(?:\n|$)', 0),
        ("BOXED", r'\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}', 0),
    ]

    for method, pattern, flags in patterns:
        matches = list(re.finditer(pattern, text, flags))
        for m in reversed(matches):
            raw = m.group(1).strip()
            cleaned_raw = raw.replace("*", "").strip().lower()
            if cleaned_raw in ("<answer>", "answer"):
                continue
            normalized = normalize_for_mode(raw, mode=mode)
            if normalized is not None and normalized.lower() != "answer":
                return normalized, method

    return None, "unparseable"


def answers_match(
    answer1: Optional[str], answer2: Optional[str], mode: str = "numeric"
) -> bool:
    """Check if two answers match under the configured ``mode`` ('numeric' or 'math')."""
    if answer1 is None or answer2 is None:
        return False

    norm1 = normalize_for_mode(answer1, mode=mode)
    norm2 = normalize_for_mode(answer2, mode=mode)

    if norm1 is None or norm2 is None:
        return False

    if norm1 == norm2:
        return True

    if mode == "math":
        f1 = _to_exact_fraction(norm1)
        f2 = _to_exact_fraction(norm2)
        if f1 is not None and f2 is not None:
            return f1 == f2

    return False
