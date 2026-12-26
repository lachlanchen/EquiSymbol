"""Second reading of the pixels and paired decisions independent of the primary reducer."""

from collections import Counter
from itertools import takewhile
import sys
import numpy as np

from research.reading_edition.recount import optimum
from . import review, seal, mask, study as s
from .study import prev, c, p

LANG = ("zh", "en")
WAYS = ("forward", "reverse")
BOOKS = tuple(prev.choose.BOOKS)


def dark(g):
    # Pillow integer-over-white and integer BT.601 grayscale. No image conversion call.
    rgba = g.pixels().astype(np.int64)
    rgb = 255 - ((255 - rgba[:, :, :3]) * rgba[:, :, 3:] + 127) // 255
    val = rgb @ np.array([19595, 38470, 7471], dtype=np.int64)
    return int(np.less(val + 32768, 128 << 16).sum())


def first(t, k):
    txt = (t or "").strip().lower()
    if k == "zh":
        if txt == "无":
            return "neither"
        return (
            "left"
            if txt.startswith("左")
            else "right"
            if txt.startswith("右")
            else None
        )
    if txt == "neither":
        return txt
    head = "".join(takewhile(lambda x: x.isalnum() or x == "_", txt))
    return head if head in {"left", "right"} else None


def rebuild(z, submitted, report, index, votes):
    raw_ref = c.read(prev.choose.E / "review.json", prev.REFERENCE)
    refs = c.read(prev.choose.W / "references.json", raw_ref["private"])
    controls = mask.previous()
    sources = s.source()["cases"]
    checks = Counter()
    for i, (row, out, r, baseline, src) in enumerate(
        zip(submitted, report, refs, controls, sources, strict=True)
    ):
        assert i == row["ordinal"] == out["id"] == r["ordinal"]
        assert out["book"] == src["book"]
        addresses, n = optimum(row["camera"], r["boxes"], src["size"])
        assert n == 1
        bank = [a["original"]["digest"] for a in row["camera"]["items"]]
        prompts = [q for q in prev.choose.questions(i) if q["kind"] == "pair"]
        for q, b, original, claim in zip(
            prompts, baseline["turns"], row["turns"], out["turns"], strict=True
        ):
            key = q["language"]
            target = list(prev.choose.requests.targets(q, r["labels"]))
            assert target == b["target"] and claim["selected"] == (
                len(set(target)) == 2
            )
            for a in prev.VIEWS:
                assert claim["choice"][a] == b["methods"][a]["exact"]
            left = None
            for mode in ("short", "long"):
                h = original["first"][mode]["packet"]
                match = False
                if h is not None:
                    packet = p.reading.opaque(z.read(h + ".eqg"))
                    order = [
                        addresses[bank.index(cell.digest)] for cell in packet.cells
                    ]
                    match = order == target
                    if mode == "short":
                        left = packet
                assert match == claim["choice"][mode]
                checks["selections"] += 1
            if left is None:
                assert not claim["choice"]["published"]
                assert claim["truth"] is None and claim["areas"] == []
                checks["unavailable"] += 1
                continue
            for way in WAYS:
                data = original["second"][way]["meta"]
                display = p.reading.opaque(z.read(data["files"]["prefix.eqg"] + ".eqg"))
                assert display.cells == (
                    left.cells if way == "forward" else left.cells[::-1]
                )
                counts = [dark(g) for g in display.cells]
                checks["tiles"] += len(counts)
                assert counts == (
                    claim["areas"] if way == "forward" else claim["areas"][::-1]
                )
                truth = "neither"
                if (
                    len(counts) == 2
                    and display.cells[0].digest != display.cells[1].digest
                ):
                    truth = (
                        "left"
                        if counts[0] > counts[1]
                        else "right"
                        if counts[1] > counts[0]
                        else "tie"
                    )
                    assert claim["gap"] == abs(counts[0] - counts[1]) / max(*counts, 1)
                if way == "forward":
                    assert claim["truth"] == truth
                answer = data["words"]
                closed = answer["stop"] in ("stop", "close") and bool(
                    (answer["text"] or "").strip()
                )
                prediction = first(answer["text"], key)
                g = claim["views"][way]
                slot = (i, key, way)
                assert g["vote"] == (
                    votes[index[slot]]["grade"] if slot in index else None
                )
                assert g["word"] == prediction and g["closed"] == closed
                assert g["right"] == (closed and prediction == truth)
                assert g["right_original"] == (closed and prediction == claim["truth"])
                if way == "forward":
                    assert claim["choice"]["published"] == (
                        closed and claim["choice"]["short"]
                    )
                assert g["whole"] == (
                    claim["choice"]["short"]
                    and closed
                    and prediction == truth
                    and g["vote"] == "complete"
                )
                checks["responses"] += 1
    return checks


def compare(data, positions, result):
    x, y = np.asarray(data, dtype=int).T
    n = len(x)
    wins = int(((x == 1) & (y == 0)).sum())
    defeats = int(((x == 0) & (y == 1)).sum())
    diff = x - y
    limits = np.percentile(np.take(diff, positions).sum(1) / n, [2.5, 97.5]).tolist()
    assert result == dict(
        n=n,
        gains=wins,
        losses=defeats,
        both=int((x * y).sum()),
        neither=int(((1 - x) * (1 - y)).sum()),
        delta=(wins - defeats) / n,
        ci=limits,
    )


def sample(rng, items, key):
    result = []
    offset = 0
    for book in BOOKS:
        m = sum(key(x) == book for x in items)
        if m:
            result.append(rng.integers(0, m, size=(10000, m)) + offset)
            offset += m
    return np.concatenate(result, axis=1)


def check_report(records, main):
    rng = np.random.default_rng(1200611)
    pages = sorted(records, key=lambda row: BOOKS.index(row["book"]))
    universe = main["all"]
    groups = {None: (pages, universe)}
    for b in BOOKS:
        groups[b] = ([row for row in pages if row["book"] == b], main["editions"][b])
    for part, scores in groups.values():
        allturns = [t for row in part for t in row["turns"]]
        for mode, total in scores["addresses"].items():
            yes = [t["choice"][mode] for t in allturns]
            assert total == dict(
                turns=sum(yes), both=sum(x * y for x, y in zip(yes[::2], yes[1::2]))
            )
        for k in ("complete", "two_requested"):
            selected = [t for t in allturns if k == "complete" or t["selected"]]
            assert len(selected) == scores[k]["n"]
            assert scores[k]["correct_and_ordered"] == sum(
                t["choice"]["published"] and t["truth"] == t["views"]["forward"]["word"]
                for t in selected
            )
        for way in WAYS:
            views = [y["views"][way] for y in allturns if y["views"][way]["vote"]]
            r = scores["meaning"][way]
            assert r["categories"] == Counter(v["vote"] for v in views)
            assert r["whole"] == sum(v["whole"] for v in views)
        assert scores["meaning"]["both"] == sum(
            all(x["whole"] for x in t["views"].values()) for t in allturns
        )
        assert scores["meaning"]["both_languages"] == sum(
            all(t["views"]["forward"]["whole"] for t in r["turns"]) for r in part
        )
    fixed = sample(rng, pages, lambda x: x["book"])
    measured = 0
    for k, v in main["paired_pages"].items():
        tasks = [
            [all(t["choice"][mode] for t in r["turns"]) for mode in ("published", k)]
            for r in pages
        ]
        compare(tasks, fixed, v)
        measured += 1
    passes = []
    for j, lang in enumerate(LANG):
        subset = [
            (row["book"], row["turns"][j])
            for row in pages
            if row["turns"][j]["truth"] in ("left", "right")
        ]
        r = main["direction"][lang]
        assert len(subset) == r["n"]
        if not subset:
            passes.append(False)
            continue
        idx = sample(rng, subset, lambda x: x[0])
        data = [
            [t["views"][side]["right_original"] for side in WAYS] for _, t in subset
        ]
        compare(data, idx, r["against_fixed_key"])
        both = sum(all(x["right"] for x in t["views"].values()) for _, t in subset)
        assert r["both"] == both
        passes.append(both * 2 >= len(subset) and r["against_fixed_key"]["ci"][0] > 0)
        measured += 1
    assert main["dependence_pass"] == all(passes)
    assert main["address_pass"] == (
        min(main["paired_pages"][name]["ci"][0] for name in prev.VIEWS) > 0
        and min(
            item["addresses"]["published"]["both"] for item in main["editions"].values()
        )
        >= 16
    )
    return measured


def main(pin):
    t = s.start("recount")
    r = s.load("result", pin)
    reading = s.load("review", r["review"])
    ledger = s.load("mask", reading["mask"])
    votes = review.load(ledger, reading["ballot"])
    w = seal.read(ledger["sealed"])
    index, _ = mask.render(w)
    records = list(c.consume(s.W / "grades.jsonl.gz", r["cases"]))
    with seal.packets(w) as z:
        counts = rebuild(z, seal.rows(w), records, index, votes)
    intervals = check_report(records, r["estimates"])
    s.publish(
        t, "recount", pin, result=pin, checks=counts, intervals=intervals, matched=True
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
