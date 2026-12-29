"""Reconstruct endpoint, pair/language aggregation and intervals from archived choices.

The rectangle test works entirely with integers. This pass treats a missing
page as a loss, even if a different edition happens to use the same heading.
"""

from collections import defaultdict
import sys
import numpy as np

from . import study as h
from .study import c

ARMS = ("parent", "single", "pair")
MODES = ("own_all", "own_last", "both_all", "both_last")


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def compatible(a, b):
    overlap = area(tuple(map(max, a[:2], b[:2])) + tuple(map(min, a[2:], b[2:])))
    return 3 * overlap >= area(a) + area(b) > 0


def rows(record, key):
    return list(c.consume(h.W / key, record["files"][key]))


def exact(raw, site, ref, port, packets):
    top = [(r["edition"], r["page"]) for r in raw["top"]]
    if raw["status"] != "ready":
        return False, False, port in top, False
    assert (raw["answer"]["edition"], raw["answer"]["page"]) == top[0]
    produced = packets[raw["packet"]]
    good = top[0] == port
    items = site["items"]
    ok = good and len(produced["boxes"]) == len(items) == len(ref["boxes"])
    if ok:
        ok = all(
            compatible(a["box"], b) for a, b in zip(items, ref["boxes"], strict=True)
        )
    return good, ok, port in top, ok and [a["label"] for a in items] == ref["labels"]


def evaluate(edition, mode, rows, output, ref, packets, site, summary, grades):
    stats = summary["scores"][mode]
    twin = defaultdict(list)
    rest = defaultdict(list)
    checks = 0
    for i, q in enumerate(rows):
        if q["edition"] != edition:
            continue
        truth = ref[q["target"]]
        loc = truth["book"], truth["page"]
        assert loc[0] == edition and output[i]["i"] == i
        hits = []
        for arm in ARMS:
            got = output[i]["responses"][arm]["selections"][mode]
            value = exact(got, site[loc], truth, loc, packets)
            report = grades[i][arm][mode]
            assert value == tuple(
                report[k] for k in ("page", "complete", "top5", "caption")
            )
            hits.append(value[1])
            checks += 1
        if q["kind"] == "pair":
            twin[q["pair"], q["language"]].append(hits)
        else:
            rest["isolated" if q["language"] == "glyph" else "direct"].append(hits)
    for tag, vector in rest.items():
        expected = stats["split"][tag]["total"]
        assert len(vector) == expected["n"]
        for a, b in zip(np.count_nonzero(vector, axis=0), ARMS, strict=True):
            assert int(a) == expected[b]["complete"]
    groups = sorted({k for k, _ in twin})
    assert all(len(r) == 4 for r in twin.values())
    outcomes = np.array(
        [[np.all(twin[s, lang], axis=0) for lang in ("zh", "en")] for s in groups],
        dtype=int,
    )
    block = stats["paired"]
    for j, arm in enumerate(ARMS):
        rates = outcomes[:, :, j]
        expected = block["scores"][arm]
        assert expected["total"] == int(np.sum(rates))
        assert expected["zh"] == int(np.sum(rates[:, 0])) and expected["en"] == int(
            np.sum(rates[:, 1])
        )
        assert expected["both"] == int((rates.sum(axis=1) == 2).sum())
    # Generate the same resampling matrix, then count multiplicities instead
    # of gathering the pairs as the primary calculation does.
    samples = np.random.default_rng(512099).choice(
        len(groups), size=(10000, len(groups))
    )
    multiplicity = np.eye(len(groups), dtype=int)[samples].sum(1)
    for j, label in enumerate(ARMS[:-1]):
        diff = outcomes[:, :, 2] - outcomes[:, :, j]
        bounds = np.percentile(
            multiplicity @ diff.sum(1) / (2 * len(groups)), [2.5, 97.5]
        )
        trial = block[label]
        assert np.allclose(trial["interval"], bounds, rtol=0, atol=1e-15)
        assert trial["gain"] == (diff > 0).sum() and trial["loss"] == (diff < 0).sum()
        assert trial["passed"] == bool(bounds[0] > 0 and (diff.sum(0) > 0).all())
    return checks


def verify(result, scan, seal, report):
    import gzip
    import json

    with gzip.open(h.file(scan, "index.json.gz")) as f:
        table = json.load(f)
    source = {(s["edition"], s["page"]): s["record"] for s in table["pages"]}
    released = h.read("emit", seal["emit"])
    controls = h.read("generic", result["control"])
    assert scan["review"] == released["review"] == controls["review"]
    questions = h.read("review", scan["review"])
    refs = c.read(h.file(questions, "reviewed.json"))
    addresses = h.read("pages", questions["pages"])["cases"]
    references = [p | r for p, r in zip(addresses, refs, strict=True)]
    held = rows(questions, "test.gz")
    output = rows(released, "responses.gz")
    grades = rows(result, "grades.gz")
    assert len(output) == len(held) == len(grades)
    source_packets = c.read(h.file(released, "packets.json"))
    n = 0
    counts = {}
    for key in h.BOOKS:
        for mode in MODES:
            n += evaluate(
                key,
                mode,
                held,
                output,
                references,
                source_packets,
                source,
                result["books"][key],
                grades,
            )
        counts[key] = sum(1 for row in held if row["edition"] == key)
    old = rows(controls, "generic.gz")
    for q in old:
        item = held[q["i"]]
        truth = references[item["target"]]
        assert (q["order"][:1] == [truth["page"]]) == grades[q["i"]]["generic"]["right"]
    assert n == released["logical"]
    books = result["books"]
    good = {tag: True for tag in ARMS}
    for k in h.BOOKS:
        trial = books[k]["scores"]["own_all"]
        for tag in ARMS:
            for part in ("direct", "isolated"):
                group = trial["split"][part]["total"]
                if group[tag]["complete"] <= group["n"] // 2:
                    good[tag] = False
        summary = trial["paired"]
        sent, isolated = [
            trial["split"][part]["total"] for part in ("direct", "isolated")
        ]
        keep = sent["single"]["complete"] - sent["pair"]["complete"]
        all_drop = keep + isolated["single"]["complete"] - isolated["pair"]["complete"]
        if (
            not summary["single"]["passed"]
            or summary["scores"]["pair"]["total"] <= summary["units"]
            or keep > sent["n"] // 20
            or all_drop > (sent["n"] + isolated["n"]) // 20
        ):
            good["pair"] = False
    pick = next((t for t in reversed(ARMS) if good[t]), None)
    assert report["course"] == pick and report["role"] == good["pair"]
    return dict(
        books=counts,
        assignments=n,
        paired_intervals=2 * len(h.BOOKS) * len(MODES),
        baseline=len(old),
        pick=pick,
    )


def main(pin):
    tick, bind = h.begin("recount", h.path("result"), h.R / "check.py")
    report = h.read("result", pin)
    seal = h.read("seal", report["seal"])
    runtime = h.read("emit", seal["emit"])
    data = h.read("directory", runtime["directory"])
    tally = verify(report, data, seal, report["decision"])
    h.publish("recount", tick, bind, result=pin, verified=True, **tally)


if __name__ == "__main__":
    main(*sys.argv[1:])
