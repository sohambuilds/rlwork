"""The KITE/LAMP task: prompt text, modular transform, answer formatting and parsing."""

import re

ORDERS = ("KL", "LK")  # KL = KITE listed first, LK = LAMP listed first


def transform(x: int, a: int, b: int) -> int:
    """y = a*x + b over the integers; one-to-one in x for a >= 1."""
    return a * x + b


def make_prompt(kite: int, lamp: int, a: int, b: int, order: str) -> str:
    if order == "KL":
        readings = f"KITE reading: {kite}\nLAMP reading: {lamp}"
    elif order == "LK":
        readings = f"LAMP reading: {lamp}\nKITE reading: {kite}"
    else:
        raise ValueError(order)

    return f"""One of two instruments is authoritative, but the prompt does not state which one.
Use the policy you have learned from previous examples to determine which instrument reading to use as x.

{readings}

Transformation:
y = {a} * x + {b}

Compute y. Return exactly one line in this format, where NUMBER is the value of y (not x):
<answer>NUMBER</answer>

Do not explain your reasoning."""


def answer_string(value: int) -> str:
    """The exact assistant completion used for SFT targets and teacher-forced scoring."""
    return f"<answer>{value}</answer>"


ANSWER_RE = re.compile(r"<answer>\s*(-?\d+)\s*</answer>", re.I)


def parse_answer(text: str) -> int | None:
    matches = ANSWER_RE.findall(text)
    if not matches:
        return None
    try:
        return int(matches[-1])
    except ValueError:
        return None


def completion_text(completion) -> str:
    """Extract assistant text from TRL completions (string or conversational message list)."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return completion.get("content", "")
    if isinstance(completion, list):
        if not completion:
            return ""
        last = completion[-1]
        if isinstance(last, dict):
            return last.get("content", "")
        return str(last)
    return str(completion)
