"""Parse one printed non-scientific number into a rational value."""

from fractions import Fraction
import re
from unicodedata import normalize


NUMBER = re.compile(
    r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)"
)


def read(text):
    inp = normalize("NFKC", str(text)).strip().replace("−", "-")
    if len(inp) > 36 or not NUMBER.fullmatch(inp):
        return None
    return Fraction(inp.replace(",", ""))


def present(x):
    if x.denominator == 1:
        return str(x.numerator)
    y = x.denominator
    for n in range(1, 20):
        if 10**n % y == 0:
            digits = str(abs(x.numerator) * 10**n // y).zfill(n + 1)
            return ("-" if x < 0 else "") + digits[:-n] + "." + digits[-n:]
    return f"{x.numerator}/{y}"
