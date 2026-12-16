"""Matched transfer. Only aggregates are published for the newspaper and review material."""

from collections import Counter, defaultdict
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
CODE = sorted(set((*prior.CODE, *run.CODE, "research/pooled_reader/transfer_grade.py")))
VIEWS = ("glyph", "image")
SLOTS = ("slot", "exact", "strict", "failed", "sites")
ALPHA = "aligned"


def rows_from_glyph(doc, typed, x, y, archive, used):
    assert doc["typed"] == typed.fingerprint and len(typed) == len(y["passage"])
    seen = {i for i, t in enumerate(y["passage"]) if not t.isspace()}
    labels = x["targets"]
    scores = defaultdict(list)
    for row, (slot, ask) in zip(doc["glyph"], product(range(2), run.large.ASK), strict=True):
        assert (row["slot"], row["ask"]) == (slot, ask)
        assert tuple(row["outputs"]) == run.NAMES
        for arm, out in row["outputs"].items():
            fail = "width" if len(y["questions"][slot]) + len(typed) > 960 else None
            assert out.get("error") == fail
            state = dict(slot=slot, view="glyph", failed=fail)
            if not fail:
                left, r = out["left"], out["right"]
                assert (
                    0 <= left < r <= len(typed)
                    and r - left <= 96
                    and 0 <= out["score"] <= 1.00001
                    and out["ns"] > 0
                )
                observed = typed.take(range(left, r))
                assert observed.fingerprint == out["visible"] == out["observed"]
                assert observed == picture(verify.verified_bytes(archive, out["rgba"]))
                used.add(out["rgba"])
                state["sites"] = list(range(left, r))
            hit, strict = old.score(state, labels[slot], seen)
            scores[arm if ask == "aligned" else arm + "-erased"].append(
                dict(**state, exact=hit, strict=strict)
            )
    return dict(scores)


def assess(doc, press, answers, pictures, seen, previous, anchor):
    small, data, target, earlier, coords, _ = previous
    assert doc["id"] == small["id"] == data["id"] == anchor["id"] == target["id"] == earlier["id"]
    assert doc["key"] == small["key"] == anchor["key"] == data["key"]
    assert run.signals(run.for_arm(doc, ALPHA)) == run.signals(small)
    typed, qs, _, _ = press.item(data)
    assert len(doc["questions"]) == 2 and doc["questions"] == [q.fingerprint for q in qs]
    assert all(len(s) == len(q) for s, q in zip(data["questions"], qs, strict=True))
    glyph = rows_from_glyph(doc, typed, target, data, answers, seen)
    image = {}
    for arm in run.NAMES:
        case = run.for_arm(doc, arm)
        rec = prior.assess(press, answers, pictures, seen, (case, *previous[1:]))
        assert rec["reachable"] == anchor["reachable"] and rec["links"] == anchor["links"]
        for style in run.VIEWS:
            key = arm if style == "linked" else arm + "-" + style
            image[key] = rec["scores"][style]
        for c in ("predict", "pages"):
            assert anchor["scores"][c] == rec["scores"][c]
            image[c] = rec["scores"][c]
    image["anchor"] = anchor["scores"]["linked"]
    for c in ("predict", "pages"):
        glyph[c] = [
            r
            for r in earlier["rows"]
            if r["model"] == c and r["question"] == "aligned" and r["view"] == "glyph"
        ]
    assert set(coords["visible"]) == {i for i, t in enumerate(data["passage"]) if not t.isspace()}

    def project(items):
        for pair in items.values():
            assert [r["slot"] for r in pair] == [0, 1]
            assert all(
                (not x["strict"] or x["exact"]) and (not x["failed"] or not x["exact"]) for x in pair
            )
        return {k: [{s: r.get(s) for s in SLOTS} for r in pair] for k, pair in items.items()}

    return dict(key=doc["key"], id=doc["id"], glyph=project(glyph), image=project(image))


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
        assert len(part) == 64
        groups[label], p = estimate(part, view, old.draws(64, old.SEED + i, reps))
        draws.append(p)
    names = tuple(draws[0])
    assert all(set(p) == set(names) for p in draws)
    assert all(k in names for k in (*run.NAMES, "aligned-erased", "predict", "pages"))
    means = {k: float(np.mean([g["arms"][k]["fraction"] for g in groups.values()])) for k in names}
    samples = {k: np.mean([p[k] for p in draws], axis=0) for k in names}
    vs = {
        k: dict(delta=means[ALPHA] - means[k], interval=old.interval(samples[ALPHA] - samples[k]))
        for k in names
        if k != ALPHA
    }

    def ok(key):
        return vs[key]["interval"][0] > 0

    def retained(key):
        langs = defaultdict(list)
        for label, summary in groups.items():
            langs[label.split("-")[0]].append(summary["vs"][key]["delta"])
        assert set(langs) == {"en", "zh"} and all(len(x) == 2 for x in langs.values())
        return all(float(np.mean(x)) >= -0.03 - 1e-12 for x in langs.values())

    test = dict(
        language=ok("blocked") and ok("offset") and ok("aligned-erased") and retained("blocked"),
        grouping=ok("fixed") and ok("aligned-erased") and retained("fixed"),
    )
    camera = 0
    standard = 0
    if view == "image":
        test["anchor_links"] = ok("aligned-raw") and ok("aligned-swapped") and ok("aligned-erased")
        camera = run.camera.train.net.PARAMETERS
        standard = 247220
    cost = train.task.COUNT + camera
    reference = 40566178 + standard
    assert cost == (401421 if view == "image" else 382551)
    par = {k: g["vs"]["pages"]["interval"][0] >= -0.03 - 1e-12 for k, g in groups.items()}
    test["parameters_100x_at_quality"] = 100 * cost <= reference and all(par.values())
    return dict(
        collections=groups,
        macro=means,
        comparisons=vs,
        decision=test,
        parity=par,
        parameters=dict(
            total=cost,
            reference=reference,
            model_camera=camera,
            reference_camera=standard,
            ratio=reference / cost,
        ),
    )


def main(pin, anchor_result):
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
    press = run.large.Press()
    records = []
    seen = set()
    with ZipFile(run.large.STORE / "pages.zip") as pictures, ZipFile(
        run.ARCHIVE / "answers.zip"
    ) as answers:
        for i, (new, oldrow, reference) in enumerate(zip(rows, corpus, older, strict=True), 1):
            records.append(assess(new, press, answers, pictures, seen, oldrow, reference))
            if i % 32 == 0:
                print("checked", i, flush=True)
        assert (
            set(answers.namelist()) == seen and len(answers.namelist()) == len(seen) == doc["distinct"]
        )
    assert len(records) == 256 and doc["calls"] == 12288
    results = {k: statistics(records, k) for k in VIEWS}
    for k, vals in results["image"]["collections"].items():
        for name, other in (("pages", "pages"), ("predict", "predict"), ("anchor", "linked")):
            control = base["collections"][k]["arms"][other]
            assert all(
                vals["arms"][name][m] == control[m]
                for m in ("exact", "both", "failed", "interval", "all_cells")
            )
    digest = save_rows(LEDGER, records)
    assert list(load_rows(LEDGER, digest)) == records and code == {k: sha(k) for k in CODE}
    write(
        OUT,
        dict(
            **results,
            answers=pin,
            prior=anchor_result,
            seed=old.SEED,
            draws=10000,
            ledger=digest,
            code=code,
            cost=receipt(box, start),
        ),
    )
    print("assessed", results["image"]["decision"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
