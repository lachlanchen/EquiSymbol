"""Audit the refusals using the frozen scores, including the cost on answerable pages."""

import gzip
import json
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import sys

ROOT = Path("evidence/stream-v1/visual-evidence")
ROWS = Path(".local/stream-v1/visual-evidence/grades.gz")
ACTIONS = (
    "original/all",
    "original/cut",
    "positive/all",
    "positive/cut",
    "evidence/all",
    "evidence/cut",
    "evidence/zero",
)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def compare(rows, summary, lang, face):
    # Two decisions on the same page must succeed for a pair to count.
    pages = defaultdict(lambda: [[], []])
    for row in rows:
        pages[row["passage"]][int(row["absent"])].append(row["id"])
    pairs = [(x, y) for yes, no in pages.values() for x, y in zip(yes, no)]
    assert len(pairs) == (summary["pairs"] if lang != "retention" else 0)
    identified = {}
    scores = summary["overall"][face] if lang != "retention" else summary[face]
    for method in ACTIONS:
        positive = set()
        spell = set()
        declined = set()
        accepted = set()
        missing = 0
        for r in rows:
            x = r["answers"][face][method]
            if x["failure"] is not None:
                missing += 1
            elif x["accepted"]:
                accepted.add(r["id"])
                if not r["absent"]:
                    if x["exact"]:
                        positive.add(r["id"])
                    if x["spelled"]:
                        spell.add(r["id"])
            elif r["absent"]:
                declined.add(r["id"])
        t = scores[method]
        assert t["positive"]["exact"] == len(positive)
        assert t["positive"]["spelled"] == len(spell)
        assert t["negative"].get("declined", 0) == len(declined)
        assert len(accepted) / len(rows) == t["coverage"] and not missing
        if lang != "retention":
            n = sum(r["absent"] for r in rows)
            value = 0.5 * (len(positive) / (len(rows) - n) + len(declined) / n)
            assert abs(value - t["balanced_site"]) < 1e-12
            both = sum(i in positive and j in declined for i, j in pairs)
            assert summary["paired"][face]["pair_successes"][method] == both
        identified[method] = positive, declined, accepted
    main, neg, issued = identified["evidence/cut"]
    parent = identified["original/all"][0]
    trainer = identified["evidence/all"][0]
    assert main == trainer & issued
    # Distinguish a lost answer from the refusal rule hiding a still-correct candidate.
    return dict(
        original_sites=len(parent),
        after_training=len(trainer),
        after_refusals=len(main),
        newly_correct=len(trainer - parent),
        newly_incorrect=len(parent - trainer),
        hidden_by_refusal=len(trainer - main),
        end_gains=len(main - parent),
        end_losses=len(parent - main),
        negative_declined=len(neg),
    )


def main(pin):
    source = ROOT / "result.json"
    if not __debug__ or not pin or digest(source) != pin:
        raise ValueError("Unverified scores")
    x = json.loads(source.read_bytes())
    assert x["ledger"] == digest(ROWS)
    groups = defaultdict(list)
    with gzip.open(ROWS) as file:
        for raw in file:
            row = json.loads(raw)
            label = row["language"] if row["kind"] == "dev" else row["kind"]
            groups[label].append(row)
    stats = {}
    assert {k: len(v) for k, v in groups.items()} == dict(en=8238, zh=1047, retention=1024)
    for lang, rows in groups.items():
        assert len({r["id"] for r in rows}) == len(rows)
        stats[lang] = {f: compare(rows, x["summary"][lang], lang, f) for f in ("clean", "jpeg")}
    result = dict(
        source=digest(Path(__file__)),
        score=pin,
        ledger=x["ledger"],
        answers=sum(map(len, groups.values())) * 14,
        changes=stats,
    )
    blob = (json.dumps(result, indent=2) + "\n").encode()
    path = ROOT / "verification.json"
    if path.exists():
        assert path.read_bytes() == blob
    else:
        path.write_bytes(blob)
    print("recounted", result["answers"], digest(path))


if __name__ == "__main__":
    main(*sys.argv[1:])
