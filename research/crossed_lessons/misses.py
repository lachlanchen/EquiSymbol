"""Describe the second reply conditional on an exact first reply. No new grades."""

import gzip
from collections import Counter
from hashlib import sha256
import json
import unicodedata

from .agreement import CHECK, ROOT, DATA, ARMS


def normalize(x):
    return "".join(
        k for k in unicodedata.normalize("NFKC", x or "").casefold() if k.isalnum()
    )


def miss(guess, gold, other, name):
    if not guess:
        return "empty"
    if guess == gold:
        return "exact"
    if guess == other:
        return "other_fact"
    if guess == name:
        return "subject"
    if guess in gold:
        return "shorter"
    if gold in guess:
        return "longer"
    return "other"


def get(path, pin):
    b = path.read_bytes()
    assert sha256(b).hexdigest() == pin
    return b


def doc(key, pin):
    return json.loads(get(ROOT / (key + ".json"), pin))


def entries(parent, key):
    return [
        json.loads(row)
        for row in gzip.decompress(
            get(DATA.parent / key, parent["files"][key])
        ).splitlines()
    ]


def main():
    check = doc("check", CHECK)
    result = doc("result", check["result"])
    seal = doc("freeze", result["freeze"])
    reads = doc("read", seal["read"])
    source = doc("population", reads["population"])
    assert all(q["verified"] for q in (check, result, seal, reads, source))
    assert reads["files"] == seal["files"]
    labels = entries(source, "ground.gz")
    assert len(labels) == 256 and all(not q["aliases"] for q in labels)
    sets = {}
    for r, t in zip(
        entries(reads, "readings.gz"), entries(result, "outcomes.gz"), strict=True
    ):
        if r["cohort"] != "wiki":
            continue
        i = r["i"]
        assert r["id"] == t["id"] == labels[i]["id"] and r["view"] == t["view"]
        name = normalize(labels[i]["entity"])
        gold = normalize(labels[i]["final"])
        other = normalize(labels[i ^ 1]["final"])
        assert name and gold and other and gold != other
        for arm in ARMS:
            scores = t["fields"][arm]

            def value(k):
                event = r["rows"][k][arm].get("event") or {}
                reply = (event.get("response") or {}).get("output") or {}
                assert reply.get("packet") == scores["packets"][k]
                return normalize(reply.get("text"))

            first = value("first")
            final = value("via")
            assert (first == name) == scores["score"]["first"] and (
                final == gold
            ) == scores["score"]["via"]
            key = (r["view"], arm)
            rows = sets.setdefault(key, [])
            assert len(rows) == i
            rows.append((first == name, miss(final, gold, other, name)))
    report = {}
    for arm in ARMS:
        picture = sets["pictured", arm]
        typein = sets["typed", arm]
        assert len(picture) == len(typein) == 256
        counts = {}
        for k in ("pictured", "typed"):
            events = Counter(v for hit, v in sets[k, arm] if hit)
            prior = result["scores"]["wiki_" + k]["table"][arm]
            assert (
                sum(events.values()) == prior["first"]
                and events["exact"] == prior["both"]
            )
            counts[k] = events
        corrections = Counter(
            v
            for (ok, v), (x, y) in zip(picture, typein, strict=True)
            if ok and v != "exact" and x and y == "exact"
        )
        counts["picture_misses_both_right_in_type"] = corrections
        counts["same_first_both_miss"] = sum(
            a and b and x != "exact" and y != "exact"
            for (a, x), (b, y) in zip(picture, typein, strict=True)
        )
        report[arm] = counts
    print(
        json.dumps(
            dict(
                check=CHECK,
                verified=True,
                script=sha256(open(__file__, "rb").read()).hexdigest(),
                counts=report,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
