"""Recount the simultaneous open-gallery bounds by counting possible samples."""

import hashlib
import json
from fractions import Fraction
from math import comb
from pathlib import Path

ROOT = Path("evidence/stream-v1/ancient/recurrent/missing/")
THEORY = Path("evidence/stream-v1/theory/lost_signs.json")
RECORD = "99dc20ab5ee3cedd60eb0f2bdf3c3ed9b998cfaa70d99670dbbd065d4fd8ae7d"
PROOF = "b6e21c4c9cbe5aa781edd5099f3fa97fa8c3ea8ee3c31187effb0e77b750a1b0"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    if not __debug__:
        raise ValueError("Verification disabled")
    assert sha(THEORY) == PROOF and sha(ROOT / "draw.json") == RECORD
    sample = json.loads((ROOT / "draw.json").read_bytes())
    module, audit = next(iter(json.loads(THEORY.read_bytes())["modules"].items()))
    assert audit["source"] == sha(module)
    assert audit["count"] == 7 and any(k.endswith(".sampling_bound") for k in audit["axioms"])
    # Calculate in terms of possible calibration subsets as in the formal argument.
    # The draw receipt instead counts choices of positions in the top prefix.
    denom = comb(1456, 808)
    numerators = {}
    for pct, k in ((1, 1), (2, 4), (5, 18)):
        failure = 1 + 648 * pct // 100
        prefix = failure + k - 1
        bad = sum(comb(prefix, a) * comb(1456 - prefix, 808 - a) for a in range(k))
        event = sample["events"][str(pct)]
        assert event["first_failure_count"] == failure and event["calibration_rank"] == k
        ratio = event["single"]
        assert int(ratio["numerator"]) * denom == int(ratio["denominator"]) * bad
        numerators[str(pct)] = bad
    all_bad = sum(numerators.values()) * 6
    assert all_bad * 1000 < 48 * denom
    union = sample["union"]
    assert all_bad * int(union["denominator"]) == denom * int(union["numerator"])
    # Independently recover the sampled positions by undoing the transpositions on indices.
    swaps = [(i, i + x) for i, x in enumerate(sample["random_offsets"])]
    assert len(swaps) == 808 and all(i <= j < 1456 for i, j in swaps)

    def selected(start):
        p = start
        for i, j in swaps:
            if p == i:
                p = j
            elif p == j:
                p = i
        return int(p < 808)

    mask = bytes(map(selected, range(1456)))
    assert sum(mask) == 808 and hashlib.sha256(mask).hexdigest() == sample["selected"]
    ratio = Fraction(all_bad, denom)
    record = dict(
        draw=RECORD,
        theory=PROOF,
        script=sha(__file__),
        sample_denominator=str(denom),
        fail_numerators={k: str(v) for k, v in numerators.items()},
        fail_union_numerator=str(all_bad),
        union=float(ratio),
    )
    raw = json.dumps(record, indent=2) + "\n"
    path = ROOT / "bound.json"
    if path.exists():
        assert path.read_text() == raw
    else:
        path.write_text(raw)
    print(sha(path), float(ratio))


if __name__ == "__main__":
    main()
