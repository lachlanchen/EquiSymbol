"""Matched transfer. Only aggregates are published for the newspaper and review material."""

from collections import Counter
from functools import lru_cache
from radial.stream_folio import Folio, Glyph
from research.printed_questions import grade as qwen
from itertools import product
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from research.visual_anchors import grade as prior
from research.answer_transfer import grade as old, verify, sources
from research.grade_stream_glance import picture
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from . import transfer as run, train

OUT = run.ROOT / "result.json"
LEDGER = run.ARCHIVE / "private-grades.gz"
CODE = sorted(set((*qwen.CODE, *prior.CODE, *run.CODE, "research/glyph_context/transfer_grade.py")))
VIEWS = ("glyph", "image")
SLOTS = ("slot", "exact", "strict", "failed", "sites")
ALPHA = "shared"
CONTROL = ("image", "unique", "text", "question")


def source(press, record, page, pictures, answers, seen):
    assert page["key"] == record["key"] and page["id"] == record["id"]
    typed, questions, image, layout = press.item(record)
    assert [q.fingerprint for q in questions] == page["questions"] and page["typed"] == typed.fingerprint
    assert run.large.png(image) == verify.verified_bytes(pictures, page["raster"])
    rgba = image.convert("RGBA")
    seen[0].add(page["raster"])
    im = page["image"]
    rects = im.get("boxes", [])
    assert len(rects) == im["visible"] and bool(im["error"]) == bool(not rects)
    pixels = [Glyph.from_image(rgba.crop(b)) for b in rects]
    recount = verify.ink_index(image.size, layout)

    @lru_cache(maxsize=None)
    def positions(left, right):
        b = rects[left:right]
        visible = verify.crop_coverage(image.size, layout, b)
        assert visible == recount(b)
        return visible

    rows = []
    expected = product(run.large.VIEWS, range(2), run.large.ASK)
    for r, e in zip(page["records"], expected, strict=True):
        view, slot, mode = e
        assert (r["view"], r["slot"], r["question"]) == e and tuple(r["arms"]) == run.NAMES
        cells = typed.cells if view == "glyph" else pixels
        for k, out in r["arms"].items():
            failure = (
                "camera" if not cells else "width" if len(cells) + len(questions[slot]) > 960 else None
            )
            assert failure == out.get("error")
            row = dict(view=view, slot=slot, question=mode, model=k, failed=failure)
            if failure is None:
                left, right = out["left"], out["right"]
                assert 0 <= left < right <= len(cells) and right - left <= 96
                strip = Folio(tuple(cells[left:right]))
                assert strip.fingerprint == out["observed"]
                assert strip == picture(verify.verified_bytes(answers, out["rgba"]))
                assert 0 <= out["score"] <= 1.00001 and out["ns"] > 0
                seen[1].add(out["rgba"])
                if view == "glyph":
                    assert out["visible"] == out["observed"]
                    sites = list(range(left, right))
                else:
                    sites = positions(left, right)
                row.update(sites=sites, left=left, right=right, ns=out["ns"])
            rows.append(row)
    return dict(
        key=record["key"],
        id=record["id"],
        printed=len(layout),
        camera_ns=im["ns"],
        visible=[i for i, p in enumerate(layout) if p.visible],
        detected=len(rects),
        unassigned=im.get("unknown", 0),
        tested=len(rows),
        geometric=positions.cache_info().currsize,
        rows=rows,
    )


def assess(doc, press, answers, pictures, seen, previous, anchor, baseline):
    small, data, target, earlier, coords, original = previous
    assert all(
        doc[k] == small[k] == data[k] == anchor[k] == target[k] == earlier[k] == baseline[k]
        for k in ("id", "key")
    )
    assert doc["raster"] == original["raster"] and run.unchanged(doc["image"], original["image"])
    assert run.signals(doc["small"]) == run.signals(small)
    small_scores = prior.assess(press, answers, pictures, seen, (doc["small"], *previous[1:]))
    assert all(small_scores[k] == anchor[k] for k in ("reachable", "links"))
    observation = source(press, data, doc, pictures, answers, (set(), seen))
    assert observation["visible"] == coords["visible"]
    observed = old.join(observation, target, data)

    def get(pair):
        assert [r["slot"] for r in pair] == [0, 1]
        assert all((not r["strict"] or r["exact"]) and (not r["failed"] or not r["exact"]) for r in pair)
        return [{s: r.get(s) for s in SLOTS} for r in pair]

    def gather(group, view, name, variant="aligned"):
        return get(
            [r for r in group["rows"] if (r["model"], r["view"], r["question"]) == (name, view, variant)]
        )

    def systems(view):
        current = {}
        for name in run.NAMES:
            for condition in run.large.ASK:
                key = name if condition == "aligned" else name + "-" + condition
                current[key] = gather(observed, view, name, condition)
        for name in ("predict", "pages"):
            current[name] = gather(earlier, view, name)
        if view == "image":
            current["anchor"] = get(anchor["scores"]["linked"])
            for name in ("predict", "pages"):
                assert current[name] == get(small_scores["scores"][name]) == get(anchor["scores"][name])
            for name in run.camera.VIEWS:
                current["small-" + name] = get(small_scores["scores"][name])
            for name in ("anchor", "predict", "pages"):
                assert [r["exact"] for r in current[name]] == baseline["truth"][name]
            for name in CONTROL:
                hits = baseline["truth"][name]
                assert len(hits) == 2 and all(isinstance(hit, bool) for hit in hits)
                current["qwen-" + name] = [dict(slot=i, exact=x) for i, x in enumerate(hits)]
        return current

    return dict(
        key=doc["key"],
        id=doc["id"],
        timed=baseline["timed"],
        glyph=systems("glyph"),
        image=systems("image"),
    )


def estimate(data, view, draws):
    metrics = {}
    y = {}
    samples = {}
    names = tuple(data[0][view])
    for k in names:
        output = [row[view][k] for row in data]
        y[k] = np.array([[int(a["exact"]) for a in case] for case in output], np.int8)
        samples[k] = y[k].mean(1)[draws].mean(1)
        m = y[k]
        metrics[k] = dict(
            n=int(m.size),
            exact=int(m.sum()),
            fraction=float(m.mean()),
            interval=old.interval(samples[k]),
            both=int(m.prod(1).sum()),
            neither=int((1 - m).prod(1).sum()),
            timed_correct=int(m[:8].sum()),
        )
        if not k.startswith("qwen-"):
            metrics[k].update(
                changed=sum(pair[0]["sites"] != pair[1]["sites"] for pair in output),
                all_cells=sum(int(a["strict"]) for pair in output for a in pair),
                failed=dict(Counter(a["failed"] for pair in output for a in pair if a["failed"])),
            )
    diffs = {}
    for k in names:
        if k == ALPHA:
            continue
        diff = y[ALPHA] - y[k]
        diffs[k] = dict(
            delta=float(diff.mean()),
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            interval=old.interval(samples[ALPHA] - samples[k]),
        )
    return dict(arms=metrics, vs=diffs), samples


def statistics(data, view, reps=10000):
    groups = {}
    draws = []
    for i, label in enumerate(sources.COLLECTIONS):
        part = [x for x in data if x["key"] == label]
        assert len(part) == 64 and all(row["timed"] == [j < 8] * 2 for j, row in enumerate(part))
        groups[label], p = estimate(part, view, old.draws(64, old.SEED + i, reps))
        draws.append(p)
    names = tuple(draws[0])
    assert all(set(p) == set(names) for p in draws)
    assert all(k in names for k in (*run.NAMES, "shared-erased", "predict", "pages"))
    means = {k: float(np.mean([g["arms"][k]["fraction"] for g in groups.values()])) for k in names}
    samples = {k: np.mean([p[k] for p in draws], axis=0) for k in names}
    vs = {
        k: dict(delta=means[ALPHA] - means[k], interval=old.interval(samples[ALPHA] - samples[k]))
        for k in names
        if k != ALPHA
    }

    def parity(key):
        return {label: g["vs"][key]["interval"][0] >= -0.03 - 1e-12 for label, g in groups.items()}

    # The small camera is a separate intervention. Attribute its cost to that view only.
    sensor = 247220 if view == "image" else 0
    weights = train.task.COUNT + sensor
    other = 40566178 + sensor
    assert weights == (16_624_555 if sensor else 16_377_335)
    return dict(
        collections=groups,
        macro=means,
        comparisons=vs,
        parity=parity("pages"),
        parameters=dict(model=weights, reader=other, camera=sensor, ratio=other / weights),
    )


def main(pin, anchor_result, generator_result):
    start = perf_counter()
    box = cpu()
    if not __debug__ or sha(prior.OUT) != anchor_result or OUT.exists() or LEDGER.exists():
        raise ValueError("Need complete comparator results and unwritten output")
    code = {k: sha(k) for k in CODE}
    doc, rows = run.frozen(pin)
    b = doc["bindings"]
    base = read(prior.OUT)
    assert base["answers"] == b["camera"] and base["code"] == {k: sha(k) for k in prior.CODE}
    _, corpus = prior.authenticate(b["camera"], base["previous"])
    older = load_rows(prior.LEDGER, base["rows"])
    assert sha(qwen.OUT) == generator_result
    other = read(qwen.OUT)
    assert other["code"] == {p: sha(p) for p in qwen.CODE}
    generators = load_rows(qwen.LEDGER, other["ledger"])
    press = run.large.Press()
    records = []
    seen = set()
    with ZipFile(run.large.STORE / "pages.zip") as pictures, ZipFile(
        run.ARCHIVE / "answers.zip"
    ) as answers:
        for i, (new, oldrow, reference, baseline) in enumerate(
            zip(rows, corpus, older, generators, strict=True), 1
        ):
            records.append(assess(new, press, answers, pictures, seen, oldrow, reference, baseline))
            if i % 32 == 0:
                print("checked", i, flush=True)
        assert (
            set(answers.namelist()) == seen and len(answers.namelist()) == len(seen) == doc["distinct"]
        )
    assert len(records) == 256 and doc["calls"] == 10240
    results = {k: statistics(records, k) for k in VIEWS}
    for k, vals in results["image"]["collections"].items():
        for name, stored_arm in (("pages", "pages"), ("predict", "predict"), ("anchor", "linked")):
            control = base["collections"][k]["arms"][stored_arm]
            assert all(
                vals["arms"][name][m] == control[m]
                for m in ("exact", "both", "failed", "interval", "all_cells")
            )
        for name in CONTROL:
            control = other["collections"][k]["scores"][name]
            assert all(
                vals["arms"]["qwen-" + name][m] == control[m]
                for m in ("n", "exact", "both", "timed_correct", "interval")
            )
    full = results["image"]
    limits = {
        g: r["vs"]["qwen-image"]["interval"][0] >= -0.03 - 1e-12 for g, r in full["collections"].items()
    }
    ref = other["price"]["learned"]["image"]
    assert ref == 2127532032 and other["comparator"] == (
        other["effects"]["image-question"]["interval"][0] > 0
    )
    quality = other["comparator"] and all(limits.values())
    n = full["parameters"]["model"]
    decision = dict(
        comparator=other["comparator"],
        limits=limits,
        quality=quality,
        reference=ref,
        reader=n,
        ratio=ref / n,
        parameters_at_quality=quality and ref >= n * 100,
    )
    digest = save_rows(LEDGER, records)
    assert list(load_rows(LEDGER, digest)) == records and code == {k: sha(k) for k in CODE}
    write(
        OUT,
        dict(
            **results,
            answers=pin,
            prior=anchor_result,
            comparison=generator_result,
            decision=decision,
            seed=old.SEED,
            draws=10000,
            ledger=digest,
            code=code,
            cost=receipt(box, start),
        ),
    )
    print("assessed", decision, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
