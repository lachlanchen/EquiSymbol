"""Verify the original geometry, transition counts and page intervals independently."""

from collections import Counter
from pathlib import Path
import sys
import numpy as np
from research.ilm_book_addresses import PREPARE, CACHE
from research.recount_book_point import direct
from research.replay_ilm_palette import transitions, verify_ci
from research import grade_ilm_matching as assess
from research.emit_ilm_palette import PARENTS
from research.read_ilm_matching import (
    DEST,
    HOME,
    ROUTES,
    book,
    FACES,
    enrolled,
    read,
    sha,
    check,
    unpack,
    write,
    sealed,
)

RESULT = HOME / "replay.json"


def main(pin):
    start = book.begin()
    check(sha(assess.OUT) == pin and not RESULT.exists(), "result pin")
    report = read(assess.OUT)
    sealed(report["native"])
    check(
        sha(assess.PAGES) == report["pages"]
        and sha(assess.ITEMS) == report["items"]
        and report["program"] == sha(Path(assess.__file__)),
        "grade pins",
    )
    cases = {(r["split"], r["page"], r["reader"], r["face"], r["id"]): r for r in unpack(assess.ITEMS)}
    pages = {(r["split"], r["page"], r["reader"], r["face"]): r for r in unpack(assess.PAGES)}
    check(len(cases) == 4584 and len(pages) == 520, "keys")
    reader = iter(unpack(DEST))
    worst = 0.0
    stats = Counter()
    verdict = []
    for split in book.COHORT:
        path = CACHE / (split + ".references.jsonl.gz")
        check(sha(path) == read(PREPARE)["private"][path.name], "original answers")
        release = report["record"][split]
        inputs = enrolled.inputs(split)
        n = len(inputs)
        freq = np.array(
            [
                np.bincount(ix, minlength=n)
                for ix in np.random.Generator(np.random.PCG64(20261230)).integers(n, size=(10000, n))
            ]
        )
        vectors = {}
        for image, original in zip(inputs, unpack(path), strict=True):
            observation = next(reader)
            leaf = image["page"]
            check(
                leaf == original["pdf_page"] == observation["page"]
                and original["source"] == image["source"],
                "original page",
            )
            with np.load(book.plan.data_path(image)) as z:
                rect = z["phase_boxes"].tolist()
            entries = original["entries"]
            names = {item["id"]: item for item in entries}
            k = len(names)
            for net in PARENTS:
                for font in FACES:
                    key = split, leaf, net, font
                    r = pages.pop(key)
                    check(r["n"] == k and r["marks"] == observation["marks"][font], "page group")
                    m = {(i, pos): {} for i in names for pos in (True, False)}
                    for batch in observation["batches"]:
                        if (batch["parent"], batch["face"]) != (net, font):
                            continue
                        for j, a in enumerate(batch["replies"], batch["start"]):
                            d = m[entries[j % k]["id"], j < k]
                            check(batch["mode"] not in d, "duplicate")
                            d[batch["mode"]] = a
                    laws = {t: Counter() for t in ROUTES}
                    moves = {t: Counter() for t in ROUTES[1:]}
                    for i, x in names.items():
                        scores = {name: direct(m, x, names, name, rect) for name in ROUTES}
                        recorded = cases.pop((*key, i))
                        check(recorded["score"] == scores, "score")
                        for name, s in scores.items():
                            stats["measurements"] += len(s)
                            laws[name].update(s)
                            if name == "align":
                                continue
                            old, new = (
                                {p: m[i, p][tag] for p in (True, False)} for tag in ("align", name)
                            )
                            change = transitions(old, new)
                            delta = s["joint"] - scores["align"]["joint"]
                            change.update(gains=int(delta > 0), losses=int(delta < 0))
                            check(change == recorded["changes"][name], "changes")
                            moves[name].update(change)
                            stats["movements"] += len(change)
                    check(laws == r["score"] and moves == r["changes"], "page counts")
                    for route in ROUTES:
                        for metric, count in laws[route].items():
                            vectors.setdefault((net, font, route, metric), []).append(count)
                    vectors.setdefault((net, font, "entries"), []).append(k)
                    stats["page_views"] += 1
        for net in PARENTS:
            r = release[net]
            clean = True
            for route in ROUTES:
                mixed = []
                for font in FACES:
                    rec = r[font]
                    for metric, tot in rec["scores"][route].items():
                        check(tot == sum(vectors[net, font, route, metric]), "aggregate")
                    if route == "align":
                        continue
                    for metric, band in rec["differences"][route].items():
                        delta = (
                            np.subtract(
                                vectors[net, font, route, metric], vectors[net, font, "align", metric]
                            )
                            / vectors[net, font, "entries"]
                        )
                        worst = max(worst, verify_ci(delta, freq, band))
                        stats["intervals"] += 1
                        if metric == "joint" and font != "ordinary":
                            mixed.append(delta)
                    if route == "page":
                        clean &= rec["scores"][route]["negative"] >= rec["scores"]["align"]["negative"]
                        if font == "ordinary":
                            clean &= rec["projection"][route]["changed"] == 0
                if route != "align":
                    worst = max(worst, verify_ci(np.add.reduce(mixed) / 3, freq, r["gap"][route]))
                    stats["intervals"] += 1
            passed = clean and r["gap"]["page"]["lo"] > 0
            check(passed == r["passed"], "paired decision")
            if net == "fixed":
                verdict.append(passed)
    check(
        next(reader, None) is None
        and not pages
        and not cases
        and len(verdict) == 2
        and all(verdict) == report["decision"],
        "unconsumed pages",
    )
    write(
        RESULT,
        dict(
            result=pin,
            code=sha(Path(__file__)),
            counts=stats,
            worst=worst,
            pass_both=all(verdict),
            cost=book.cost(start),
        ),
    )
    print(sha(RESULT), stats, worst, verdict)


if __name__ == "__main__":
    main(*sys.argv[1:])
