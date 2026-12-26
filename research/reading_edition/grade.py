"""Compare ordered, stopped quotations. Text length never supplies a semantic grade."""

from collections import Counter
import sys

import numpy as np
from radial.stream_folio import Glyph
from equisymbol.visual_dialogue import ink
from research.scan_alphabet import grade as earlier
from . import study as s
from .study import c, choose
from .seal import verify


def history():
    release = c.read(choose.E / "result.json", s.OLD)
    setup = c.read(choose.E / "review.json", s.REFERENCE)
    refs = c.read(choose.W / "references.json", setup["private"])
    old = list(c.consume(choose.W / "judgments.jsonl.gz", release["judgments"]))
    src = c.read(choose.OUT, s.SOURCE)["cases"]
    if not len(refs) == len(src) == len(old) == 64:
        raise ValueError("Different study population")
    return list(zip(src, refs, old, strict=True))


def result(turn, match, target):
    if turn["status"] == "unavailable":
        return dict(
            actual=[],
            usable=False,
            exact=False,
            letters=0,
            natural=False,
            written=False,
        )
    raw = turn["answer"]["record"]
    actual = [match.get(m["digest"], -1) for m in turn["aligned"]]
    texts = [p["text"] for p in raw["parts"] if "text" in p]
    letters = sum(ch.isalpha() for part in texts if part for ch in part)
    natural = raw["stop"] in ("stop", "close")
    assert raw["valid"] == (natural and all(x is not None for x in texts))
    return dict(
        actual=actual,
        usable=raw["valid"],
        exact=bool(raw["valid"] and actual == target),
        letters=letters,
        natural=natural,
        written=True,
    )


def evaluate(item, source, ref, previous):
    i = source["ordinal"]
    assert i == ref["ordinal"] == item["index"] == previous["ordinal"]
    assert ref["png"] == source["png"] == previous["png"] == item["source"]
    relevant = [q for q in choose.questions(i) if q["kind"] == "pair"]
    assert len(relevant) == 2
    match = earlier.positions(ref, item["camera"], source["size"])
    turns = []
    for j, q in enumerate(relevant):
        target = list(choose.requests.targets(q, ref["labels"]))
        measures = {
            name: result(item["views"][name]["turns"][j], match, target)
            for name in s.VIEWS
        }
        history = {}
        for k, rows in previous["arms"].items():
            if k not in (*s.VIEWS, "compact"):
                continue
            (old,) = [x for x in rows if x["question"] == q["prompt"]]
            assert old["targets"] == target and old["kind"] == "pair"
            history[k] = old["exact"]
        turns.append(
            dict(target=target, methods=measures, old=history, language=q["language"])
        )
    assert sorted(turns[0]["target"]) == sorted(turns[1]["target"])
    return dict(
        id=i,
        book=source["book"],
        page=source["page"],
        turns=turns,
        geo=item["geometry"],
        ready=item["camera"]["status"] == "ready",
        boxes=len(match),
        expected=len(ref["boxes"]),
    )


def tally(rows, view):
    both = []
    tall = Counter()
    for row in rows:
        together = []
        for q in row["turns"]:
            a = q["methods"][view]
            two = len(set(q["target"])) == 2
            extra = a["letters"] >= 8
            for key, val in dict(
                all=True,
                written=a["written"],
                stop=a["natural"],
                valid=a["usable"],
                exact=a["exact"],
                distinct=two,
                distinct_exact=two and a["exact"],
                enough=extra,
                enough_exact=extra and a["exact"],
                absent=not q["target"],
                absent_exact=not q["target"] and a["exact"],
            ).items():
                tall[key] += int(val)
            together.append(a["exact"])
        both.append(int(all(together)))
    return dict(tall, pages=len(rows), both=sum(both)), both


def counts(rows):
    stats, values = {}, {}
    for view in s.VIEWS:
        stats[view], values[view] = tally(rows, view)
    for view in (*s.VIEWS, "compact"):
        flags = [[q["old"][view] for q in r["turns"]] for r in rows]
        stats["prior_" + view] = dict(
            exact=sum(sum(f) for f in flags), both=sum(map(all, flags))
        )
    g = Counter(r["geo"]["status"] for r in rows)
    choices = [r["geo"] for r in rows if r["geo"]["status"] == "ok"]
    geometry = dict(
        states=dict(g),
        strict=sum(a["best"] < a["equal"] for a in choices),
        tied=sum(a["best"] == a["equal"] for a in choices),
        worse=sum(a["best"] > a["equal"] for a in choices),
        boxes=sum(x["n"] for x in choices),
    )
    for k in ("best", "equal"):
        scale = [880 * 192 / a[k] for a in choices]
        geometry[k + "_mean_scale"] = float(np.mean(scale)) if scale else None
    return dict(
        total=len(rows),
        ready=sum(r["ready"] for r in rows),
        matched=sum(r["boxes"] for r in rows),
        reference=sum(r["expected"] for r in rows),
        arms=stats,
        geometry=geometry,
    ), values


def difference(x, y, idx):
    a = np.array(x) - np.array(y)
    assert len(a) == idx.shape[1]
    limits = np.quantile(a[idx].mean(1), [0.025, 0.975])
    return dict(
        delta=float(a.mean()),
        gains=int((a > 0).sum()),
        losses=int((a < 0).sum()),
        ci=limits.tolist(),
    )


def summarize(rows):
    rng = np.random.Generator(np.random.PCG64(1200509))
    summary = {}
    experiments = []
    samples = []
    for book in choose.BOOKS:
        chosen = [r for r in rows if r["book"] == book]
        assert len(chosen) == 32
        summary[book], results = counts(chosen)
        draw = rng.integers(0, 32, (10000, 32))
        summary[book]["spelling_minus_horizontal"] = difference(
            results["spelling"], results["horizontal"], draw
        )
        experiments.append(chosen)
        samples.append(draw)
    total, results = counts(sum(experiments, []))
    idx = np.hstack((samples[0], 32 + samples[1]))
    total["spelling_minus_horizontal"] = difference(
        results["spelling"], results["horizontal"], idx
    )
    decision = dict(
        positive_pooled=total["spelling_minus_horizontal"]["ci"][0] > 0,
        positive_both=all(
            r["spelling_minus_horizontal"]["ci"][0] > 0 for r in summary.values()
        ),
        majority={
            view: all(r["arms"][view]["both"] >= 16 for r in summary.values())
            for view in s.VIEWS
        },
    )
    return dict(editions=summary, all=total, decision=decision)


def shipping(rows):
    readings = []
    for r, (path, qs), case in zip(
        rows, s.shipping(), c.read(s.PAGES, s.SHIPPING)["cases"]["rows"], strict=True
    ):
        assert r["source"] == c.sha(path) and path.stem == case["name"]
        photo = ink.photo(path.read_bytes())
        boxes = case["boxes"]
        marks = [Glyph.from_image(photo.crop(b)).digest for b in boxes]
        assert [ink.visual_hash(photo.crop(b)) for b in boxes] == case["crop_rgb"]
        match = {h: i for i, h in enumerate(marks)}
        assert len(match) == 4
        entry = r["views"]["automatic"]
        for turn, prompt, target in zip(
            entry["turns"], qs, case["expected"], strict=True
        ):
            row = result(turn, match, [target])
            row.update(
                page=path.stem,
                question=prompt,
                expected=target,
                source=r["source"],
                addresses=[m["number"] for m in turn["aligned"]],
                expected_digest=marks[target],
                actual_digests=[m["digest"] for m in turn["aligned"]],
                preview=turn["proof"],
                method=entry["sheet"]["kind"],
            )
            readings.append(row)
    assert len(readings) == 8
    return readings


def main(pin):
    start = s.begin("result")
    seal = s.read("sealed", pin)
    assert seal["authenticated"]
    archive = s.read("write", seal["write"])
    outputs = verify(archive)
    bound = seal["bindings"] | s.bind(
        s.path("sealed"),
        s.R / "grade.py",
        "research/scan_alphabet/grade.py",
        choose.E / "result.json",
        choose.E / "review.json",
    )
    items = [evaluate(row, *h) for row, h in zip(outputs[:64], history(), strict=True)]
    demos = shipping(outputs[64:])
    s.publish(
        "result",
        start,
        bound,
        seal=pin,
        private=c.rows(s.W / "grades.jsonl.gz", items),
        estimates=summarize(items),
        shipping=demos,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
