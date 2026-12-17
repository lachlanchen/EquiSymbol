"""How often does supplying the marks recover an incorrect page answer?

Only compare frozen predictions. A geometric witness permits a crop interval,
but says nothing about its probability under a trained reader. The glyph
control changes both the marks and the cut locations. Report observed changes
in both directions, never infer an oracle choice at inference.
"""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import gzip
import json
import sys

PUBLIC = Path("evidence/stream-v1/visual-reading")
LEDGER = Path(".local/stream-v1/visual-reading/grades.jsonl.gz")


def checked(path, pin):
    s = path.read_bytes()
    if sha256(s).hexdigest() != pin:
        raise ValueError("Check the frozen inputs")
    return s


def split(question, clean):
    """Return an exhaustive, disjoint reason for each miss on an image."""
    if question["exact"]:
        if not question["reachable"]:
            raise ValueError("Missing geometric witness")
        return "hit"
    if not question["reachable"]:
        return "no_interval"
    if clean["exact"]:
        return "possible_hit_separated"
    return "possible_miss_separated"


def differences(docs, arm, control):
    labels = ("hit", "no_interval", "possible_hit_separated", "possible_miss_separated")
    by = {
        k: Counter(
            questions=0,
            separated=0,
            generator=0,
            same_sites=0,
            exact_visible_sequence=0,
            exact_centers=0,
        )
        for k in labels
    }
    for d in docs:
        pairs = d["scores"]
        camera = d["sensors"][arm]
        for q, g, w in zip(pairs[arm], pairs["glyph"], pairs[control], strict=True):
            assert q["slot"] == g["slot"] == w["slot"]
            bucket = by[split(q, g)]
            bucket.update(
                questions=1,
                separated=int(g["exact"]),
                generator=int(w["exact"]),
                same_sites=int(g["sites"] == q["sites"]),
                exact_visible_sequence=int(camera["visible_edits"] == 0),
                exact_centers=int(camera["ink"] == camera["recovered"]),
            )
    assert sum(x["questions"] for x in by.values()) == len(docs) * 2
    return by


def report(source):
    raw = json.loads(checked(PUBLIC / "result.json", source))
    docs = [json.loads(line) for line in gzip.decompress(checked(LEDGER, raw["ledger"])).splitlines()]
    assert len({d["id"] for d in docs}) == len(docs) == raw["counts"] == 512
    result = {}
    for view in ("clean", "jpeg"):
        leader = "qwen-" + view
        for camera in ("joint", "local"):
            arm = camera + "-" + view
            totals = {}
            verified = 0
            for name, data in raw["all"]["collections"].items():
                cohort = [d for d in docs if d["key"] == name]
                assert len(cohort) == data["n"] == 128
                verified += len(cohort)
                bands = differences(cohort, arm, leader)
                ref = data["scores"]
                assert bands["hit"]["questions"] == ref[arm]["hits"]
                assert bands["no_interval"]["questions"] == ref[arm]["n"] - ref[arm]["reachable"]
                assert sum(k["separated"] for k in bands.values()) == ref["glyph"]["hits"]
                assert sum(k["generator"] for k in bands.values()) == ref[leader]["hits"]
                assert (
                    bands["hit"]["questions"] - bands["hit"]["separated"]
                    == data["comparisons"]["glyph/" + arm]["losses"]
                )
                totals[name] = bands
            assert verified == len(docs)
            totals["pooled"] = differences(docs, arm, leader)
            for band, stats in totals["pooled"].items():
                for key, n in stats.items():
                    assert n == sum(v[band][key] for c, v in totals.items() if c != "pooled")
            result[arm] = totals
    return dict(
        assessment=source,
        grades=raw["ledger"],
        source=sha256(Path(__file__).read_bytes()).hexdigest(),
        units="questions",
        descriptive=True,
        views=result,
    )


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Do not disable validation")
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2))
