"""Upper bounds for repairs confined to incomplete answers. No neural calls."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import gzip
from math import fsum
import json
from sys import argv

STUDY = "stream-v1/tied-writing/translation"
PUBLIC = Path("evidence") / STUDY
RAW = Path(".local") / STUDY


def verified(p, h):
    raw = p.read_bytes()
    if sha256(raw).hexdigest() != h:
        raise ValueError("Unrecognized cohort")
    return raw


def support(items):
    n = len(items)
    held = Counter()
    penalty = 0
    scores = []
    both = []
    for r in items:
        a, b = (r["outputs"][k] for k in ("tied", "shared"))
        end = bool(a["grades"]["ended"])
        other = bool(b["grades"]["ended"])
        if end != (a["answer"]["valid"] and a["answer"]["stop"] == "eos"):
            raise ValueError("Incorrect ending")
        capped = a["answer"]["stop"] == "cap"
        if not end and not capped:
            raise ValueError("Unexpected output status")
        if capped and a["events"]["actions"] != 192:
            raise ValueError("Budget discrepancy")
        held["cap" if capped else "end"] += 1
        held["loop_caps"] += int(capped and a["period"] > 0)
        x, y = (float(z["grades"]["ended_chrf"]) for z in (a, b))
        assert 0 <= x <= 1.00000001 and 0 <= y <= 1.00000001
        if capped:
            assert x == 0
        scores.append(x)
        penalty += y
        if end and other:
            both.append(x - y)
    return dict(
        **held,
        n=n,
        tied=fsum(scores) / n,
        shared=penalty / n,
        best_possible_cap_repair=(fsum(scores) + held["cap"]) / n,
        best_possible_loop_cap_repair=(fsum(scores) + held["loop_caps"]) / n,
        both=len(both),
        gap_contributed_by_both=fsum(both) / n,
    )


def check(pin):
    score = json.loads(verified(PUBLIC / "wmt20.json", pin))
    entries = list(
        map(
            json.loads,
            gzip.decompress(
                verified(RAW / "wmt20.jsonl.gz", score["ledger"])
            ).splitlines(),
        )
    )
    assert len(entries) == len({r["id"] for r in entries}) == score["n"]
    blocks = {}
    for k in ("en", "zh"):
        row = support([r for r in entries if r["direction"] == k])
        old = score["groups"]["wmt20_" + k]
        both = old["endings"]["shared"]["patterns"]["both"]
        assert (
            both["count"] == row["both"]
            and abs(both["contribution"] - row["gap_contributed_by_both"]) < 1e-12
        )
        assert row["n"] == old["n"]
        for a in ("tied", "shared"):
            assert abs(row[a] - old["value"][a]) < 1e-12
        blocks[k] = row
    avg = {
        k: fsum(v[k] for v in blocks.values()) / 2
        for k in (
            "tied",
            "shared",
            "gap_contributed_by_both",
            "best_possible_cap_repair",
            "best_possible_loop_cap_repair",
        )
    }
    return dict(
        code=sha256(Path(__file__).read_bytes()).hexdigest(),
        source=pin,
        split=blocks,
        macro=avg,
    )


if __name__ == "__main__":
    print(json.dumps(check(argv[1]), indent=2, sort_keys=True))
