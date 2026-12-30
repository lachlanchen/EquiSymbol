"""Judge an unmodified article session against the frozen pilot key."""

from collections import Counter
from zipfile import ZipFile
import sys
from rapidfuzz.distance import Levenshtein
from . import study as s, delivery, whole
from .study import c


def normalize(obj):
    return "".join(i for i in c.normalize(obj) if i.isalnum())


def close(doc, archive, ledger, group, writer):
    used = set()
    with ZipFile(s.file(doc, archive)) as z:
        hashes = set(z.namelist())
        assert len(hashes) == len(z.namelist()) == doc["blobs"]
        size = 0
        for k in hashes:
            buf = z.read(k)
            assert c.digest(buf) == k
            size += len(buf)
        assert size == doc["bytes"]
        rows = list(s.rows(doc, ledger))
        order = iter(rows)
        for (paper, path), entry in zip(group, doc["documents"], strict=True):
            assert entry["pages"] == paper["pages"] and c.sha(path) == entry["sha"]
            for idx, q in enumerate(paper["prompts"]):
                for kind in ("typed",) if writer else ("typed", "photo"):
                    line = next(order)
                    assert (line["source"], line["index"], line["kind"]) == (
                        entry["sha"],
                        idx,
                        kind,
                    )
                    if kind == "photo":
                        used.add(line["question"])
                        assert z.read(line["question"]) == whole.picture(q)
                    else:
                        assert line["question"] == c.digest(q)
                    r = line["record"]
                    if r is None:
                        assert line["error"]
                        continue
                    assert line["error"] is None and len(r["hits"]) == 5
                    assert [v["rank"] for v in r["hits"]] == list(range(1, 6))
                    assert (
                        r["document"]["fields"] == entry["regions"]
                        and r["document"]["pages"] == entry["pages"]
                    )
                    assert r["document"]["optics"]["weights"] == whole.app.LINE
                    for h in r["hits"]:
                        assert 1 <= h["page"] <= entry["pages"]
                    used.update(r["hashes"].values())
                    assert r["hashes"]["question.eqg"] == r["question"]["eqg"]
                    if r["reply"]:
                        reply = r["reply"]
                        assert reply["rank"] == 1
                        assert reply["proposed"]["eqg"] == r["hashes"]["answer.eqg"]
                        assert reply["original"]["eqg"] == r["hashes"]["original.eqg"]
                        if reply["source"] == "quote":
                            assert (
                                r["quote_on_page"]["page"] == r["hits"][0]["page"]
                                and "evidence.png" in r["hashes"]
                            )
                    if writer:
                        from equisymbol.document_eye import conversation

                        conversation.replay(
                            r["companion"],
                            {
                                k.removeprefix("writer-"): z.read(h)
                                for k, h in r["hashes"].items()
                                if k.startswith("writer-")
                            },
                        )
        assert used == hashes and next(order, None) is None
        return rows


def credit(doc, tag, indices, rows, group, keys, writer):
    counts = Counter()
    full = []
    for j in indices:
        article = group[j][0]
        assert len(keys[j]) == 8
        for k, (q, (aliases, pages)) in enumerate(
            zip(article["prompts"], keys[j], strict=True)
        ):
            assert aliases and pages and all(1 <= a <= article["pages"] for a in pages)
            line = rows[article["digest"], k, tag]
            item = line["record"]
            counts["n"] += 1
            readings = []
            proposed = observed = None
            stop = False
            origin = "unavailable"
            if item:
                readings = [e["page"] for e in item["hits"]]
                observed = item["question"]["text"]
                if writer:
                    x = item["companion"]["answer"]
                    proposed = x["text"]
                    origin = "companion"
                    stop = x["stop"] in ("stop", "close") and x["valid"]
                    counts["stop_" + x["stop"]] += 1
                elif item["reply"]:
                    x = item["reply"]
                    proposed = x["proposed"]["text"]
                    origin = x["source"]
                    stop = proposed is not None
            else:
                counts["errors"] += 1
            counts[origin] += 1
            expected = normalize(q)
            counts["query_exact"] += observed == q
            counts["query_normalized"] += normalize(observed or "") == expected
            counts["query_edits"] += Levenshtein.distance(
                expected, normalize(observed or "")
            )
            counts["query_characters"] += len(expected)
            counts["complete"] += stop
            counts["displayed"] += bool(proposed)
            direct = bool(readings and readings[0] in pages)
            anypage = bool(set(readings).intersection(pages))
            ok = bool(stop and normalize(proposed) in set(map(normalize, aliases)))
            counts["first"] += direct
            counts["first_five"] += anypage
            counts["exact"] += ok
            counts["joint"] += ok and direct
            full.append(
                dict(
                    index=k,
                    paper=j,
                    answer_match=ok,
                    first=direct,
                    five=anypage,
                    origin=origin,
                    rendered=observed == q,
                    complete=stop,
                )
            )
    return dict(counts=counts, records=full)


def score(
    pin,
    stage="whole",
    name="actual",
    archive=whole.MATERIAL,
    ledger=whole.LEDGER,
    writer=False,
):
    t, b = s.begin(
        name,
        s.R / "actual.py",
        s.R / "whole.py",
        s.R / "delivery.py",
        c.check(s.path(stage), pin),
    )
    doc = s.read(stage, pin)
    group = list(whole.original())
    replies = close(doc, archive, ledger, group, writer)
    # The entire two-format run must have closed before opening the key.
    questions = c.read(s.path("questions"), delivery.QUESTION)
    key = s.W / "pilot-key.json"
    keys = c.read(key, questions["key_sha256"])
    assert len(keys) == len(group)
    b.update(c.pins([key, s.path("questions")]))
    rows = {(r["source"], r["index"], r["kind"]): r for r in replies}
    assert len(replies) == len(rows) == (24 if writer else 48)
    results = {}
    for tag in ("typed",) if writer else ("typed", "photo"):
        x = credit(doc, tag, range(3), rows, group, keys, writer)
        split = [
            credit(doc, tag, [j], rows, group, keys, writer)["counts"] for j in range(3)
        ]
        assert x["counts"] == sum(split, Counter())
        results[tag] = {**x, "by_paper": split}
    s.finish(name, t, b, source=pin, writer=writer, conditions=results)


if __name__ == "__main__":
    score(sys.argv[1])
