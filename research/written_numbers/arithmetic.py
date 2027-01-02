"""Exact rational checks on closed answers. No calculator runs during generation."""

from fractions import Fraction
import re
from unicodedata import normalize

UNSIGNED = r"(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
SIGNED = r"[+-]?" + UNSIGNED
LITERAL = re.compile(SIGNED)
TOKEN = re.compile(UNSIGNED + r"|[()+*/\-]")
PRINTED = re.compile(r"(?:(?<![0-9])[+-])?" + UNSIGNED)


def value(raw):
    raw = raw.strip(" ")
    if not LITERAL.fullmatch(raw):
        raise ValueError("Invalid decimal field")
    return Fraction(raw.replace(",", ""))


def printed(text):
    return tuple(value(token) for token in PRINTED.findall(normalize("NFKC", text)))


class Expression:
    """Strict recursive descent. None propagates an undefined numerical result."""

    def __init__(self, text):
        if len(text) > 128:
            raise ValueError("Expression outside the visible strip")
        self.tokens = []
        i = 0
        while i < len(text):
            if text[i] == " ":
                i += 1
            else:
                token = TOKEN.match(text, i)
                if not token:
                    raise ValueError("Unsupported character")
                self.tokens.append(token[0])
                i = token.end()
        self.at = 0

    def peek(self):
        if self.at < len(self.tokens):
            return self.tokens[self.at]
        return None

    def atom(self):
        token = self.peek()
        if token is None:
            raise ValueError("Missing number")
        self.at += 1
        if token in ("+", "-"):
            v = self.atom()
            return v if token == "+" or v is None else -v
        if token == "(":
            v = self.add()
            if self.peek() != ")":
                raise ValueError("Missing closing parenthesis")
            self.at += 1
            return v
        return value(token)

    def multiply(self):
        v = self.atom()
        while self.peek() in ("*", "/"):
            op = self.peek()
            self.at += 1
            right = self.atom()
            if v is None or right is None or op == "/" and right == 0:
                v = None
            elif op == "*":
                v *= right
            else:
                v /= right
        return v

    def add(self):
        v = self.multiply()
        while self.peek() in ("+", "-"):
            op = self.peek()
            self.at += 1
            right = self.multiply()
            if v is None or right is None:
                v = None
            elif op == "+":
                v += right
            else:
                v -= right
        return v

    def result(self):
        v = self.add()
        if self.peek() is not None:
            raise ValueError("Trailing expression")
        return v


def audit(text, mode):
    if mode == "number":
        return value(text), 0, 0, False
    if mode != "work" or text.count("|") != 1:
        raise ValueError("Expected a single final separator")
    equations, field = text.split("|")
    final = value(field)
    total = hits = 0
    for expression in equations.split(";"):
        if expression.count("=") != 1:
            raise ValueError("Expected a single equality")
        left, right = expression.split("=")
        proposed = value(right)
        calculated = Expression(left).result()
        hits += int(calculated == proposed)
        total += 1
    return final, total, hits, proposed == final


def grade(out, mode, key):
    target = value(key)
    text = out["text"] if out else ""
    stopped = bool(out and out["stop"] == "eos")
    has = bool(text)
    read = printed(text)
    last = bool(read and read[-1] == target)
    length = equal = 0
    final = None
    agrees = False
    if has:
        try:
            final, length, equal, agrees = audit(text, mode)
        except ValueError:
            pass
    correct = stopped and final == target
    return dict(
        requests=1,
        answered=int(stopped and has),
        absent=int(not out),
        empty=int(stopped and not has),
        capped=int(bool(out) and not stopped),
        valid=int(final is not None),
        malformed=int(has and final is None),
        last=int(last),
        last_end=int(stopped and last),
        equations=length,
        true_equations=equal,
        consistent=int(agrees and equal == length),
        exact=int(correct),
        joint=int(correct and agrees and equal == length),
    )


def visible(question, proposal, target):
    original = printed(question)
    same = proposal is not None and original == printed(proposal)
    return dict(
        quantities=len(original),
        visible=int(bool(original)),
        same=int(same),
        unseen=int(value(target) not in original),
    )
