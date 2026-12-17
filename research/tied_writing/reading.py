"""Decode actual tied answer images against the registered two-question panels."""

import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from research.context_writing import grade as past, free
from research.context_writing.grade import registered, r, replay
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows
from . import capture as c
from research.folded_writing import reading as prior
from .capture import NEW, CROPS, e, src

PUBLIC = e.PUBLIC / "reading.json"
LEDGER = e.LOCAL / "reading.jsonl.gz"
SEED = 602982
LABELS = tuple(NEW + "-" + v for v in free.CONDITIONS)
PHYSICAL = ("glyph", *r.VIEWS)


def rebuild(pin):
    b, cards = c.closed(pin)
    original = c.earlier.report(c.earlier.RESULT, b["earlier"], c.earlier.__file__)
    qa = c.earlier.report(past.RESULT, original["assessments"]["answers"], past.__file__)
    parent = c.earlier.report(c.first.PUBLIC, b["decision"], c.first.__file__)
    previous_scores = c.earlier.report(prior.PUBLIC, parent["assessments"]["answers"], prior.__file__)
    assert previous_scores["freeze"] == b["before"] and previous_scores["previous"] == sha(past.RESULT)
    assert qa["release"] == b["free"] == sha(free.FREEZE)
    freeze = read(free.FREEZE)
    visual = freeze["binding"]["visual"]
    history = past.parity.before(qa["previous"], visual)
    study = free.STUDY
    archived = free.original.closed(study, visual)
    press, docs, photos = free.original.enrollment(study)
    previous = replay.native_rows(study, archived, docs, photos)
    assert archived["register"] == replay.hash_cells(replay.stamps())
    assert set(previous) == {d["id"] for d in docs}
    flags = replay.exposure.verify(archived["bindings"]["inputs"][2])
    assert sha(r.Y) == read(r.OUT)["targets"]
    base = load_rows(r.PRIVATE / "grades.jsonl.gz", history["ledger"])
    other = load_rows(prior.LEDGER, previous_scores["ledger"])
    incoming = c.answers(cards[NEW], CROPS)
    face = free.BookInput("trained")
    decoder = past.old.pen.visual.Interpreter.load(read(src.PUBLIC.parent / "fit.json")["replay"])
    known = past.lexicon().known
    found = set()
    with ZipFile(study.archive / "pages.zip") as pages, ZipFile(study.archive / "crops.zip") as crops:
        for n, (d, photo, y, old, match) in enumerate(
            zip(docs, photos, read(r.Y), base, other, strict=True), 1
        ):
            key = d["id"]
            assert key == photo["id"] == y["id"] == old["id"] == match["id"]
            assert d["key"] == y["key"] == old["key"] == match["key"]
            assert old["overlap"] == flags[key] == match["overlap"]
            assert len(y["targets"]) == 2 and set(match["scores"]) == set((*past.LABELS, *prior.LABELS))
            actual = past.streams(d, face, press, photo, previous[key], pages, crops)
            added = {label: [] for label in LABELS}
            for question, info in free.turns(d, face, actual):
                assert info["uid"] not in found
                found.add(info["uid"])
                item = next(incoming)
                assert {k: v for k, v in item.items() if k != "reply"} == info
                outputs = added[NEW + "-" + info["view"]]
                slot = info["slot"]
                assert len(outputs) == slot
                outputs.append(
                    past.score(question, info, item["reply"], d, y["targets"][slot], decoder, known)
                )
            assert all(len(items) == 2 for items in added.values())
            yield dict(match, scores={**match["scores"], **added})
            if n % 64 == 0:
                print("replayed", n, flush=True)
    assert not list(incoming) and len(found) == free.COUNT


def contrasts():
    for v in free.CONDITIONS:
        for arm in (*past.ARMS, prior.NEW):
            yield NEW + "-" + v, arm + "-" + v
    yield NEW + "-glyph", NEW + "-erased"
    for v in r.VIEWS:
        yield NEW + "-" + v, NEW + "-glyph"


def summarize(entries, repeats=past.REPEATS):
    # All conditions and both questions share an article bootstrap index.
    labels = (*past.LABELS, *prior.LABELS, *LABELS)
    parts = {}
    totals = {k: [] for k in labels}
    matrices = {k: [] for k in labels}
    for i, tag in enumerate(r.NAMES):
        docs = [a for a in entries if a["key"] == tag]
        n = len(docs)
        if not n:
            raise ValueError("A whole collection is absent")
        samples = registered.reference.draws(n, SEED + i, repeats)
        w = np.asarray([np.bincount(j, minlength=n) for j in samples], dtype="f8")
        assert w.shape == (repeats, n) and np.all(w.sum(1) == n)
        scores = {}
        for label in labels:
            groups = [[a["grades"] for a in d["scores"][label]] for d in docs]
            rows = [row for group in groups for row in group]
            m = np.asarray([[row["exact"] for row in group] for group in groups], dtype="i8")
            assert m.shape == (n, 2) and np.isin(m, [0, 1]).all()
            values = w @ np.column_stack([m.sum(1), m.prod(1)]) / np.array([2 * n, n])
            scores[label] = dict(
                **{k: sum(x[k] for x in rows) for k in past.FIELDS},
                n=2 * n,
                rate=float(m.mean()),
                both=int(m.prod(1).sum()),
                f1=float(np.mean([x["f1"] for x in rows])),
                interval=registered.interval(values[:, 0]),
                both_interval=registered.interval(values[:, 1]),
            )
            matrices[label].append(m)
            totals[label].append(values)
        tests = {}
        for a, b in contrasts():
            gap = matrices[a][-1] - matrices[b][-1]
            dist = totals[a][-1] - totals[b][-1]
            tests[a + "/" + b] = dict(
                delta=float(gap.mean()),
                gains=int((gap > 0).sum()),
                losses=int((gap < 0).sum()),
                interval=registered.interval(dist[:, 0]),
                both_interval=registered.interval(dist[:, 1]),
            )
        parts[tag] = dict(n=n, scores=scores, comparisons=tests)
    assert sum(s["n"] for s in parts.values()) == len(entries)

    def mean_whole(label):
        return float(np.mean([p["scores"][label]["both"] / p["n"] for p in parts.values()]))

    macro = {}
    for label, draws in totals.items():
        boot = np.mean(draws, axis=0)
        macro[label] = dict(
            rate=float(np.mean([u.mean() for u in matrices[label]])),
            both=mean_whole(label),
            interval=registered.interval(boot[:, 0]),
            both_interval=registered.interval(boot[:, 1]),
        )
    comparisons = {}
    for a, b in contrasts():
        key = a + "/" + b
        terms = [d["comparisons"][key] for d in parts.values()]
        gap = np.mean(np.asarray(totals[a]) - np.asarray(totals[b]), axis=0)
        comparisons[key] = dict(
            delta=float(np.mean([x["delta"] for x in terms])),
            gains=sum(x["gains"] for x in terms),
            losses=sum(x["losses"] for x in terms),
            both=mean_whole(a) - mean_whole(b),
            interval=registered.interval(gap[:, 0]),
            both_interval=registered.interval(gap[:, 1]),
        )
    return dict(collections=parts, macro=macro, comparisons=comparisons)


def judge(report):
    gates = {}
    for view in PHYSICAL:
        tag = NEW + "-" + view + "/folded-" + view
        limit = report["comparisons"][tag]["interval"][0]
        worst = min(x["comparisons"][tag]["delta"] for x in report["collections"].values())
        gates[view] = dict(worst=worst, lower=limit, passes=limit > -0.02 and worst >= -0.03)
    changed = report["comparisons"][NEW + "-glyph/" + NEW + "-erased"]["interval"][0] > 0
    return dict(
        views=gates, question_effect=changed, passes=changed and all(g["passes"] for g in gates.values())
    )


def main(pin):
    start = perf_counter()
    root = src.bounds(8, False)
    past.cv2.setNumThreads(1)
    if PUBLIC.exists() or LEDGER.exists():
        raise FileExistsError("Retain first reading")
    sig = save_rows(LEDGER, rebuild(pin))
    entries = list(load_rows(LEDGER, sig))
    assert len({d["id"] for d in entries}) == len(entries) == 512
    clean = [d for d in entries if not d["overlap"]]
    assert len(clean) == 508
    full = summarize(entries)
    assert all(p["n"] == 128 for p in full["collections"].values())
    restricted = summarize(clean)
    old = read(prior.PUBLIC)
    for result, field in [(full, "all"), (restricted, "without_pretraining_matches")]:
        for t, group in result["collections"].items():
            previous = old[field]["collections"][t]["scores"]
            for a in (*past.LABELS, *prior.LABELS):
                assert all(
                    previous[a][k] == v
                    for k, v in group["scores"][a].items()
                    if not k.endswith("interval")
                )
    outcome = judge(full)
    cost = src.receipt(root, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        PUBLIC,
        dict(
            freeze=pin,
            previous=sha(prior.PUBLIC),
            ledger=sig,
            code=sha(__file__),
            documents=len(entries),
            new_records=free.COUNT,
            all=full,
            without_pretraining_matches=restricted,
            seeds=[SEED + i for i in range(len(r.NAMES))],
            draws=past.REPEATS,
            decision=outcome,
            cost=cost,
        ),
    )
    print("terminal", sha(PUBLIC), outcome, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
