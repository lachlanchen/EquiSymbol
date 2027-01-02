"""Factor a fixed alphabet by visual components. The classes do not depend on test labels."""

from collections import Counter
from unicodedata import normalize

HELD = "óüàảếợ"
BASIC = "".join(chr(i) for i in range(32, 127))
EXTRA = "".join(chr(i) for i in (*range(161, 384), *range(0x1EA0, 0x1EFA)) if i != 173)
EXTRA += "ƠơƯư…•―—–″′„“”‘’€™№"
SYMBOLS = BASIC + EXTRA
assert len(set(SYMBOLS)) == len(SYMBOLS)
IDS = {s: i for i, s in enumerate(SYMBOLS, 1)}
# No Unicode character represents the unclassified cell. CTC blank is 0.
OTHER = len(SYMBOLS) + 1
COUNT = OTHER + 1


def tidy(text):
    return " ".join(normalize("NFC", text).split())


def part(letter):
    pieces = normalize("NFD", letter)
    return pieces[0], pieces[1:]


PARTS = [part(letter) for letter in SYMBOLS] + [(None, "")]
BASES = tuple(dict.fromkeys(x[0] for x in PARTS))
ACCENTS = tuple(dict.fromkeys(x[1] for x in PARTS))
BASE = tuple(BASES.index(x) for x, _ in PARTS)
ACCENT = tuple(ACCENTS.index(y) for _, y in PARTS)
assert len(set(PARTS)) == len(PARTS)


def components(marks):
    counts = Counter(marks)
    if not counts or set(HELD).intersection(counts):
        raise ValueError("The withheld characters must be absent from camera training")
    evidence = {}
    for s in HELD:
        x, y = part(s)
        evidence[s] = dict(
            base=sum(n for z, n in counts.items() if part(z)[0] == x),
            accent=sum(n for z, n in counts.items() if part(z)[1] == y),
        )
    return evidence
