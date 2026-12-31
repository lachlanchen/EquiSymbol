"""Bounded, exact arithmetic for an inspected page. No expression execution."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
import re

SCALAR = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+"
TOK = re.compile(r"\s*(" + SCALAR + r"|[()+*/-])")
UNITS = ("none", "thousand", "million", "billion", "percent")
OPS = {
    "+": Fraction.__add__,
    "-": Fraction.__sub__,
    "*": Fraction.__mul__,
    "/": Fraction.__truediv__,
}


def show(v):
    """Display nearest hundredth, ties away from zero. Preserve full precision separately."""
    u = abs(v) * 100
    amount = (2 * u.numerator + u.denominator) // (2 * u.denominator)
    sign = "-" if v < 0 and amount else ""
    return (
        (sign + str(amount // 100) + "." + str(amount % 100).zfill(2))
        .rstrip("0")
        .rstrip(".")
    )


@dataclass(frozen=True)
class Calculation:
    formula: str
    unit: str
    value: Fraction
    operands: tuple[str, ...]
    operations: int

    def record(self, index=None):
        if index is None:
            index = {}
        operands = []
        for digits in self.operands:
            witness = index.get(str(Fraction(digits.replace(",", ""))), ())
            operands.append(
                dict(
                    digits=digits,
                    count=len(witness),
                    examples=list(islice(witness, 4)),
                )
            )
        return dict(
            formula=self.formula,
            unit=self.unit,
            rational=str(self.value),
            rounded=show(self.value),
            operations=self.operations,
            operands=operands,
            traced=all(term["count"] > 0 for term in operands),
        )


class _Parser:
    def __init__(self, formula):
        self.source = formula
        self.pos = 0
        self.ops = 0
        self.terms = []
        self.advance()

    def advance(self):
        if self.pos == len(self.source):
            self.current = ""
            return
        match = TOK.match(self.source, self.pos)
        if not match:
            raise ValueError("Unrecognized symbol")
        self.current = match.group(1)
        self.pos = match.end()

    def expression(self, n=0, rank=1):
        if n > 12:
            raise ValueError("Too many nested operations")
        sign = 1
        if self.current == "-" or self.current == "+":
            if self.current == "-":
                sign = -1
            self.advance()
        if self.current == "(":
            self.advance()
            term = self.expression(n + 1)
            if self.current != ")":
                raise ValueError("Incomplete parentheses")
            self.advance()
        else:
            digits = self.current
            if (
                len(self.terms) >= 24
                or len(digits) > 34
                or not re.fullmatch(SCALAR, digits)
            ):
                raise ValueError("Expected a number within the input limits")
            self.terms.append(digits)
            term = Fraction(digits.replace(",", ""))
            self.advance()
        value = sign * term
        while self.current in OPS:
            op = self.current
            level = 1 if op in ("+", "-") else 2
            if level < rank:
                break
            self.advance()
            right = self.expression(n + 1, level + 1)
            if op == "/" and right == 0:
                raise ValueError("Zero denominator")
            self.ops += 1
            value = OPS[op](value, right)
            if max(value.numerator.bit_length(), value.denominator.bit_length()) > 512:
                raise ValueError("Expression out of range")
        return value


def parse(text, *, literal=False):
    if not isinstance(text, str) or len(text) > 384 or text.count("|") != 1:
        raise ValueError("Expected one line with number or calculation and unit")
    body, unit = (s.strip() for s in text.split("|"))
    unit = unit.lower()
    if unit not in UNITS or not body or "\n" in body or "\r" in body:
        raise ValueError("Unrecognized scale or extra lines")
    formula = body.translate(str.maketrans({"×": "*", "÷": "/", "−": "-"}))
    if literal and not re.fullmatch(r"[+-]?(?:" + SCALAR + r")", formula):
        raise ValueError("Expected a single number")
    p = _Parser(formula)
    result = p.expression()
    if p.current or p.pos != len(formula):
        raise ValueError("Additional terms or incomplete grouping")
    return Calculation(body, unit, result, tuple(p.terms), p.ops)
