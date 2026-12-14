"""Reserve one finite-population sample independently of all scores and glyph addresses."""

import hashlib
from fractions import Fraction
from itertools import combinations
import json
from math import comb
from pathlib import Path
import secrets
import sys

ROOT = Path("evidence/stream-v1/ancient/recurrent/missing/")
PLAN = "8410302d80afbeb20bb6675ee003d21395eaaabf84ba4d59d9904eef11f2b23a"
OLD = "b96f60e0f3adaccb7c3354459838aa3f00830b9db6656dd3b89a4431f668626f"
DRAW = ROOT / "draw.json"
CALIBRATE = 808
TEST = 648
TOTAL = CALIBRATE + TEST
PRESENT = 801
LIMITS = ((1, 1), (2, 4), (5, 18))
METHODS = 6


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rank_failure(calibrate, held, at_least, rank):
    """Probability that at_least held rows occur before rank calibration rows in strict order."""
    if not (1 <= rank <= calibrate and 1 <= at_least <= held):
        raise ValueError("out of range rank or event size")
    h = at_least + rank - 1
    total = comb(calibrate + held, h)
    favorable = sum(comb(calibrate, j) * comb(held, h - j) for j in range(rank))
    return Fraction(favorable, total)


def rational(q):
    return dict(numerator=str(q.numerator), denominator=str(q.denominator), value=float(q))


def exhaustive():
    splits = conditions = 0
    for n in range(2, 11):
        for c in range(1, n):
            trials = list(combinations(range(n), c))
            splits += len(trials)
            for k in range(1, c + 1):
                for m in range(1, n - c + 1):
                    # 0-based index of the kth calibration mark minus the k-1 earlier ones
                    count = sum(a[k - 1] - (k - 1) >= m for a in trials)
                    assert rank_failure(c, n - c, m, k) == Fraction(count, len(trials))
                    conditions += 1
    return dict(max_population=10, splits=splits, conditions=conditions)


def place(draw):
    if len(draw) != CALIBRATE:
        raise ValueError("incomplete draw")
    positions = list(range(TOTAL))
    for i, k in enumerate(draw):
        if type(k) is not int or not 0 <= k < TOTAL - i:
            raise ValueError("invalid rank")
        positions[i], positions[i + k] = positions[i + k], positions[i]
    selected = frozenset(positions[:CALIBRATE])
    assert len(selected) == CALIBRATE
    return selected


def report(draw):
    hits = place(draw)
    selection = bytes(int(i in hits) for i in range(TOTAL))
    rows = {}
    upper = Fraction()
    for pct, k in LIMITS:
        m = TEST * pct // 100 + 1
        c = rank_failure(CALIBRATE, TEST, m, k)
        upper += METHODS * c
        rows[str(pct)] = dict(
            calibration_rank=k, first_failure_count=m, single=rational(c), all_six=rational(METHODS * c)
        )
    assert upper < Fraction(48, 1000)
    return dict(
        design=PLAN,
        source=OLD,
        code=digest(__file__),
        present=PRESENT,
        missing=TOTAL,
        calibration=CALIBRATE,
        test=TEST,
        method_count=METHODS,
        random_offsets=draw,
        selected=hashlib.sha256(selection).hexdigest(),
        events=rows,
        union=rational(upper),
        exhaustive=exhaustive(),
    )


def restore(pin):
    if digest(DRAW) != pin:
        raise ValueError("wrong sampling record")
    entry = json.loads(DRAW.read_text())
    offsets = entry["random_offsets"]
    assert entry == report(offsets)
    return place(offsets)


def main():
    if (
        not __debug__
        or len(sys.argv) != 1
        or digest(ROOT / "design.md") != PLAN
        or digest(ROOT.parent / "reservation.json") != OLD
    ):
        raise ValueError("unverified study")
    if DRAW.exists():
        raise FileExistsError("use the original sample")
    checks = exhaustive()
    with DRAW.open("x") as handle:
        offsets = [secrets.randbelow(TOTAL - i) for i in range(CALIBRATE)]
        result = report(offsets)
        assert result["exhaustive"] == checks
        json.dump(result, handle, indent=2)
        handle.write("\n")
    assert restore(digest(DRAW)) == place(offsets)
    print(digest(DRAW), result["union"]["value"], checks)


if __name__ == "__main__":
    main()
