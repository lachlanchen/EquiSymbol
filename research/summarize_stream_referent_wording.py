"""Group locked illustrated responses by the original wording schedule."""

import sys
import hashlib
from collections import Counter
import gzip
import json
from pathlib import Path

BASE = Path("evidence/stream-v1/illustrated/referents")
LOCAL = Path(".local/stream-v1/illustrated/referents")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def summarize(expected):
    measurement = BASE / "measurements.json"
    assert sha(measurement) == expected
    path = LOCAL / "grade.jsonl.gz"
    assert sha(path) == json.loads(measurement.read_text())["scores"]
    report = {
        "measurements": expected,
        "source": sha(Path(__file__)),
        "schedule": sha(Path("research/stream_referents.py")),
        "forms": {},
    }
    with gzip.open(path) as stream:
        cases = [json.loads(s) for s in stream]
    selected = [x for x in cases if x["item"]["task"] == "stages" and not x["reverse"]]
    for offset, lang in enumerate(["en", "zh"]):
        for i in range(6):
            g = [x for x in selected if x["lang"] == lang and (x["id"] + offset) % 6 == i]
            assert len(set(x["key"] for x in g)) == len(g) and 42 <= len(g) <= 43
            box = report["forms"][f"{lang}/{i+1}"] = {"n": len(g)}
            for arm in g[0]["detail"]:
                selected_names = [x["detail"][arm]["literal"] or "" for x in g]
                correct = [x["key"] == t for x, t in zip(g, selected_names, strict=True)]
                assert all(ok == x["rows"][arm]["title"] for x, ok in zip(g, correct, strict=True))
                misses = Counter(
                    t.replace(x["key"], "@")
                    for x, t, ok in zip(g, selected_names, correct, strict=True)
                    if not ok
                )
                box[arm] = {
                    "title": sum(correct),
                    "complete": sum(x["rows"][arm]["main"] for x in g),
                    "common_wrong_shapes": [[s, n] for s, n in misses.most_common() if n >= 5],
                }
    return report


if __name__ == "__main__":
    report = summarize(*sys.argv[1:])
    (BASE / "wording.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
