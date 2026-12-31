"""Take every compatible unused pair from the original screened order."""

from collections import Counter
from zipfile import ZipFile, ZIP_STORED
import sys
import orjson

from research.answer_bridge import population as src
from research.answer_bridge.study import key
from . import study as s
from .study import first, c


def remainder(rows, original):
    ordered = list(src.pairs(list(src.unique(rows)), False))
    old = ordered[: first.PAIRS]
    used = [x for group in old for x in group]
    assert len(used) == len(original) == 128
    for r, t in zip(used, original, strict=True):
        assert r["ids"] == t["components"] and r["id"] == t["original"]
        assert key("public", r["id"]) == t["id"]
    earlier = {src.norm(q) for r in used for q in src.asked(r)}
    blocks = src.Runs(sorted({src.norm(q) for r in used for q in src.bodies(r)}))
    keep = []
    hits = Counter()
    for batch in ordered[first.PAIRS :]:
        if any(src.norm(q) in earlier for r in batch for q in src.asked(r)):
            hits["question"] += 1
        elif any(blocks.hit(src.norm(v)) for r in batch for v in src.bodies(r)):
            hits["passage_47"] += 1
        else:
            keep.append(batch)
    assert len(ordered) == first.PAIRS + sum(hits.values()) + len(keep)
    return keep, dict(
        compatible=len(ordered),
        earlier=first.PAIRS,
        excluded=dict(hits),
        remaining=len(keep),
    )


def paint(groups, printer):
    keys = set()
    requests = []
    labels = []
    chars = 0
    with ZipFile(s.W / src.MEDIA, "x", compression=ZIP_STORED) as z:
        for j, group in enumerate(groups):
            for k, item in enumerate(group):
                i = 2 * j + k
                row = src.request(group, k)
                tag = key("public", item["id"])
                row.update(i=i, pair=j, donor=i ^ 1, id=tag)
                n, m = src.prints(row, printer, z, keys)
                assert m == 5
                chars += n
                requests.append(row)
                labels.append(
                    dict(
                        i=i,
                        id=tag,
                        original=item["id"],
                        components=item["ids"],
                        entity=item["entity"],
                        final=item["final"],
                        aliases=item["aliases"],
                    )
                )
    files = {
        src.MEDIA: c.sha(s.W / src.MEDIA),
        src.INPUTS: c.rows(s.W / src.INPUTS, requests),
        src.PRIVATE: c.rows(s.W / src.PRIVATE, labels),
    }
    ids = c.digest("".join(x["id"] for x in labels))
    return files, dict(
        count=len(labels),
        pairs=len(groups),
        ids=ids,
        characters=chars,
        images=5 * len(labels),
        unique=len(keys),
        structured=sum(
            ">>" in x["prompt"] or ">>" in x["prefix"] + x["suffix"] for x in requests
        ),
    )


def training(previous, records, excluded):
    block = {src.norm(q) for r in records for q in src.asked(r)}
    runs = src.Runs(sorted({src.norm(p) for r in records for p in src.bodies(r)}))
    count = 0
    for batch in first.rows(previous, src.TRAIN):
        for x in batch:
            questions = {src.norm(q) for q in src.asked(x)}
            assert questions.isdisjoint(block) and not any(
                runs.hit(src.norm(p)) for p in src.bodies(x)
            )
            assert (questions | {src.norm(x["slot"])}).isdisjoint(excluded)
            count += 1
    assert count == 14336
    return count


def main(pin):
    assert pin == s.EARLIER
    t, b = s.begin("panel", s.R / "panel.py", *src.dependencies())
    source = first.read("population", s.PANEL)
    edition = c.read(first.path("edition"), first.EDITION)
    c.verify(edition["bindings"])
    assert source["verified"] and source["qualification"]
    previous = list(first.rows(source, src.PRIVATE))
    guard, _ = src.spans.protected()
    printer = src.printshop.Print("en")
    counts = {}
    with ZipFile(c.check(src.ARCHIVE, edition["archive"])) as z:

        def content(k):
            return z.open(edition["members"][k]["file"])

        with content("excluded") as f:
            exclusions = orjson.loads(f.read())
        old, history, prior = src.inherited(exclusions)
        with content("dev") as f:
            dev = src.choose(
                map(orjson.loads, f), "dev", old, history, guard, None, printer, counts
            )
        del old, history
    assert prior == source["previous"]
    assert all(source["counts"]["dev"][k] == v for k, v in counts["dev"].items())
    assert len(list(src.unique(dev))) == 222
    test, coverage = remainder(dev, previous)
    total = training(
        source, dev, {src.norm(z["question"]) for v in exclusions.values() for z in v}
    )
    files, screen = paint(test, printer)
    print(coverage, screen, flush=True)
    s.finish(
        "panel",
        t,
        b,
        previous=pin,
        screened=counts["dev"],
        training=total,
        coverage=coverage,
        development=screen,
        qualification=len(test) >= 16,
        files=files,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
