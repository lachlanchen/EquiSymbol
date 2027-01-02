"""Reconstruct the operand references of one visible numerical trace.

The held question enters through its sequence of input quantities only.
No label, numeral appended by the model or alternate decoded answer is an
operand unless it is part of an observed example in the other three strips.
"""

from dataclasses import dataclass
from fractions import Fraction
from . import arithmetic as audit


@dataclass(frozen=True)
class Row:
    # Postfix operator sequence. Each "n" denotes one unsigned numeral.
    shape: tuple
    operands: tuple
    result: Fraction


class Parser(audit.Expression):
    """Retain unary operators and argument order. Never evaluate input as code."""

    def atom(self):
        token = self.peek()
        self.at += 1
        if token in ("+", "-"):
            self.atom()
            self.ops.append("u" + token)
        elif token == "(":
            self.add()
            if self.peek() != ")":
                raise ValueError("Unclosed calculation")
            self.at += 1
        elif token is None:
            raise ValueError("Missing operand")
        else:
            self.args.append(audit.value(token))
            self.ops.append("n")

    def chain(self, primary, tokens):
        primary()
        while self.peek() in tokens:
            op = self.peek()
            self.at += 1
            primary()
            self.ops.append(op)

    def multiply(self):
        self.chain(self.atom, ("*", "/"))

    def add(self):
        self.chain(self.multiply, ("+", "-"))

    def trace(self):
        self.ops = []
        self.args = []
        self.result()
        return tuple(self.ops), tuple(self.args)


def evaluate(shape, args):
    it = iter(args)
    stack = []
    for step in shape:
        if step == "n":
            stack.append(next(it))
        elif step in ("u+", "u-"):
            if step == "u-":
                stack[-1] *= -1
        else:
            b = stack.pop()
            a = stack.pop()
            if step == "+":
                v = a + b
            elif step == "-":
                v = a - b
            elif step == "*":
                v = a * b
            elif step == "/":
                if not b:
                    return None
                v = a / b
            else:
                raise ValueError("Invalid operation")
            # Abort the audit rather than truncate a value or silently downgrade it.
            if max(v.numerator.bit_length(), v.denominator.bit_length()) > 32768:
                raise OverflowError("Check the resource bound for this computation")
            stack.append(v)
    assert len(stack) == 1 and next(it, None) is None
    return stack[0]


def observe(reply):
    if not reply or reply["stop"] != "eos":
        return None
    raw = reply["text"]
    try:
        _, n, correct, agrees = audit.audit(raw, "work")
    except ValueError:
        return None
    if not agrees or correct != n:
        return None
    result = []
    for line in raw.partition("|")[0].split(";"):
        calculation, number = line.split("=")
        shape, args = Parser(calculation).trace()
        value = audit.value(number)
        assert evaluate(shape, args) == value
        result.append(Row(shape, args, value))
    return tuple(result)


@dataclass(frozen=True)
class Plan:
    # Each operand has a list of source references. A negative index
    # refers to results from earlier operations (-1 denotes line one).
    shape: tuple
    options: tuple


def infer(examples):
    """Find compatible source references from the three recorded calculations."""
    assert len(examples) == 3
    if any(not rows for inputs, rows in examples):
        return "inconsistent", None
    outlines = [tuple(row.shape for row in rows) for inputs, rows in examples]
    if len(set(outlines)) > 1:
        return "structure", None
    if len({rows[-1].result for inputs, rows in examples}) == 1:
        return "constant", None
    columns = {}
    for j, key in enumerate(zip(*(x for x, r in examples), strict=True)):
        columns.setdefault(key, []).append(j)
    plan = []
    for i, rows in enumerate(zip(*(r for x, r in examples), strict=True)):
        sites = []
        for key in zip(*(r.operands for r in rows), strict=True):
            choices = list(columns.get(key, ()))
            if key[0] == key[1] == key[2]:
                assert key[0] >= 0
                choices.append(key[0])  # Fraction, including for integer constants
            if not choices:
                return "unsupported", None
            sites.append(tuple(choices))
        columns.setdefault(tuple(r.result for r in rows), []).append(-i - 1)
        plan.append(Plan(rows[0].shape, tuple(sites)))
    return "ready", tuple(plan)


def collect(plan, inputs):
    """Apply the pointwise test to the new input. The entire trace must agree."""
    trace = []
    for row in plan:
        operands = []
        for columns in row.options:
            vals = set()
            for k in columns:
                if isinstance(k, Fraction):
                    vals.add(k)
                elif k < 0:
                    vals.add(trace[-1 - k].result)
                else:
                    vals.add(inputs[k])
            assert vals
            if len(vals) > 1:
                return "ambiguous", None
            operands.append(vals.pop())
        result = evaluate(row.shape, operands)
        if result is None:
            return "undefined", None
        trace.append(Row(row.shape, tuple(operands), result))
    return "success", tuple(trace)


def predict(three, held):
    """The sole held input is the visible numerical content of the new question."""
    assert len(three) == 3
    if held is None or any(x is None for x, r in three):
        return "missing", None
    if any(len(x) != len(held) for x, r in three):
        return "width", None
    status, plan = infer(three)
    if plan is None:
        return status, None
    return collect(plan, held)
