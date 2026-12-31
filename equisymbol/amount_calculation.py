"""A closed language of exact calculations on preceding, visible replies.

The positions use negative offsets. -1 always denotes the latest answer, even
when that answer is not a number. The program vocabulary never sees a target
during generation.
"""

from decimal import Decimal
from fractions import Fraction
from itertools import combinations
import re

PAIRS = tuple(combinations(range(-4, 0), 2))
OPERATIONS = (
    "add",
    "subtract",
    "reverse_subtract",
    "multiply",
    "divide",
    "reverse_divide",
    "change",
    "reverse_change",
)
ACTIONS = (None,) + tuple((i, j, k) for i, j in PAIRS for k in OPERATIONS)
UNIT = 100000
RANGE = 10**20
TOLERANCE = Fraction(1, UNIT)
# U.S. decimal notation, optional currency sign, accounting negatives and
# one optional trailing full stop. Never infer the unit from the reference.
FORM = re.compile(
    r"(?P<sign>[+-]?)\s*(?P<dollar>\$?)\s*(?P<n>(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)(?:[Ee][+-]?[0-9]{1,2})?)\s*(?P<pct>%?)\.?"
)


def number(text):
    if not isinstance(text, str) or len(text) > 96:
        return None
    value = text.strip().replace("−", "-")
    negative = value.startswith("(") and value.endswith(")")
    if negative:
        value = value[1:-1].strip()
    if value.startswith(("$-", "$+")):
        value = value[1] + "$" + value[2:]
    m = FORM.fullmatch(value)
    if not m or (negative and m["sign"]) or (m["dollar"] and m["pct"]):
        return None
    coefficient = Fraction(Decimal(m["n"].replace(",", "")))
    if m["pct"]:
        coefficient /= 100
    if negative or m["sign"] == "-":
        coefficient = -coefficient
    return coefficient if abs(coefficient) <= RANGE else None


def fixed(x):
    """Exact round-to-even. A printed minus zero is never needed."""
    if x is None or abs(x) > RANGE:
        return None
    n = round(Fraction(x) * UNIT)
    whole, rem = divmod(abs(n), UNIT)
    return ("-" if n < 0 else "") + f"{whole}.{rem:05d}".rstrip("0").rstrip(".")


def evaluate(op, x, y):
    if x is None or y is None:
        return None
    if op.startswith("reverse_"):
        x, y = y, x
        op = op.removeprefix("reverse_")
    x, y = Fraction(x), Fraction(y)
    if op == "add":
        return x + y
    if op == "subtract":
        return x - y
    if op == "multiply":
        return x * y
    if op == "change":
        return None if y == 0 else (x - y) / y
    if op == "divide":
        return None if y == 0 else x / y
    raise ValueError("Unknown operation")


def execute(action, history):
    """Return an explanatory trace, or decline without trying a second program."""
    if (
        not isinstance(action, int)
        or isinstance(action, bool)
        or not 0 <= action < len(ACTIONS)
    ):
        raise ValueError("Bad action")
    code = ACTIONS[action]
    if code is None:
        return None
    i, j, k = code
    if len(history) < -i:
        return None
    x, y = history[i], history[j]
    if x is None or y is None:
        return None
    ans = fixed(evaluate(k, number(x), number(y)))
    if ans is None:
        return None
    if k.startswith("reverse_"):
        x, y = y, x
        i, j = j, i
        k = k.removeprefix("reverse_")
    return dict(
        index=action,
        operation=k,
        turns=[len(history) + i + 1, len(history) + j + 1],
        operands=[x, y],
        result=ans,
    )


def good(text, target):
    if not isinstance(text, str):
        return False
    if isinstance(target, str) and target.strip().casefold() in ("yes", "no"):
        return text.strip().casefold().removesuffix(".") == target.strip().casefold()
    val = number(text)
    base = number(str(target))
    return val is not None and base is not None and abs(val - base) <= TOLERANCE


def positives(history, target):
    """Training marginal. Equivalent arithmetic results share the label."""
    out = []
    for idx in range(1, len(ACTIONS)):
        v = execute(idx, history)
        if v is not None and good(v["result"], target):
            out.append(idx)
    return out or [0]
