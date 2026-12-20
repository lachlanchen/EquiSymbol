"""Read the visible answers back in matched pairs from original article rasters."""

from time import perf_counter
from zipfile import ZipFile
import sys

import numpy as np

from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from research.tied_writing import reading as prior
from . import capture as c

past, free, reg = prior.past, prior.free, prior.registered
SEED, REPEATS = prior.SEED, past.REPEATS
ARMS = ("tied", *c.NEW)
LABELS = tuple(a + "-" + v for a in ARMS for v in free.CONDITIONS)
PUBLIC = c.data.HERE / "reading.json"
LEDGER = c.data.PRIVATE / "reading.jsonl.gz"


def previous(b):
    tag = read(c.e.BASE_DECISION)["assessments"]["answers"]
    card = c.original.earlier.report(prior.PUBLIC, tag, prior.__file__)
    assert card["freeze"] == b["earlier"] and card["documents"] == 512
    return card


def rows(cards, old):
    answers = {a: c.original.answers(cards[a], c.original.CROPS) for a in c.NEW}
    history = load_rows(prior.LEDGER, old["ledger"])
    study = free.STUDY
    enrollment = free.original.enrollment(study)
    press, docs, images = enrollment
    src = read(free.FREEZE)["binding"]["visual"]
    scans = free.original.closed(study, src)
    archive = prior.replay.native_rows(study, scans, docs, images)
    flags = prior.replay.exposure.verify(scans["bindings"]["inputs"][2])
    assert prior.replay.hash_cells(prior.replay.stamps()) == scans["register"]
    assert sha(prior.r.Y) == read(prior.r.OUT)["targets"]
    decoder = past.old.pen.visual.Interpreter.load(
        read(c.src.PUBLIC.parent / "fit.json")["replay"]
    )
    known = past.lexicon().known
    face = free.BookInput("trained")
    used = set()
    with ZipFile(study.archive / "pages.zip") as pages, ZipFile(
        study.archive / "crops.zip"
    ) as crops:
        pairs = zip(docs, images, history, read(prior.r.Y), strict=True)
        for i, (doc, photo, match, y) in enumerate(pairs, 1):
            uid = doc["id"]
            assert uid == photo["id"] == match["id"] == y["id"]
            assert y["key"] == match["key"] == doc["key"]
            assert match["overlap"] == flags[uid] and len(y["targets"]) == 2
            visual = past.streams(doc, face, press, photo, archive[uid], pages, crops)
            reports = {label: [] for label in LABELS}
            for q, info in free.turns(doc, face, visual):
                assert info["uid"] not in used
                used.add(info["uid"])
                slot = info["slot"]
                before = "tied-" + info["view"]
                assert len(reports[before]) == slot
                reports[before].append(match["scores"][before][slot])
                for a, stream in answers.items():
                    item = next(stream)
                    assert {k: v for k, v in item.items() if k != "reply"} == info
                    grade = past.score(
                        q, info, item["reply"], doc, y["targets"][slot], decoder, known
                    )
                    reports[a + "-" + info["view"]].append(grade)
            assert all(len(v) == 2 for v in reports.values())
            yield dict(id=uid, key=doc["key"], overlap=flags[uid], scores=reports)
            if i % 64 == 0:
                print("replayed", i, flush=True)
    assert len(used) == free.COUNT and all(not list(s) for s in answers.values())


def contrasts():
    for i, a in enumerate(c.NEW, 1):
        for b in ARMS[:i]:
            for v in free.CONDITIONS:
                yield a + "-" + v, b + "-" + v
        yield a + "-glyph", a + "-erased"


def summarize(entries, repeats=REPEATS):
    collections = {}
    boot = {k: [] for k in LABELS}
    n = len(entries)
    if not n or n != len({v["id"] for v in entries}):
        raise ValueError("Need unique articles")
    for i, tag in enumerate(prior.r.NAMES):
        local = [r for r in entries if r["key"] == tag]
        m = len(local)
        if not m:
            raise ValueError("Incomplete evaluation")
        samples = reg.reference.draws(m, SEED + i, repeats)
        w = np.stack([np.bincount(j, minlength=m) for j in samples]).astype("f8")
        assert w.shape == (repeats, m) and np.all(w.sum(1) == m)
        tab = {}
        exact = {}
        for key in LABELS:
            block = [[row["grades"] for row in doc["scores"][key]] for doc in local]
            a = np.asarray([[r["exact"] for r in pair] for pair in block])
            if a.shape != (m, 2) or not np.isin(a, [0, 1]).all():
                raise ValueError("Each article needs two graded answers")
            a = a.astype("i8")
            exact[key] = a
            b = w @ np.column_stack([a.sum(1), a.prod(1)]) / np.array([2 * m, m])
            boot[key].append(b)
            lines = [x for pair in block for x in pair]
            tab[key] = dict(
                **{k: sum(r[k] for r in lines) for k in past.FIELDS},
                n=2 * m,
                rate=float(a.mean()),
                both=int(a.prod(1).sum()),
                f1=float(np.mean([r["f1"] for r in lines])),
                interval=reg.interval(b[:, 0]),
                both_interval=reg.interval(b[:, 1]),
            )
        terms = {}
        for a, b in contrasts():
            diff = exact[a] - exact[b]
            draws = boot[a][-1] - boot[b][-1]
            terms[a + "/" + b] = dict(
                delta=float(diff.mean()),
                gains=int((diff > 0).sum()),
                losses=int((diff < 0).sum()),
                interval=reg.interval(draws[:, 0]),
                both_interval=reg.interval(draws[:, 1]),
            )
        collections[tag] = dict(n=m, scores=tab, comparisons=terms)
    assert sum(d["n"] for d in collections.values()) == n
    macro = {}
    for label, x in boot.items():
        draws = np.mean(x, axis=0)
        macro[label] = dict(
            rate=float(
                np.mean([g["scores"][label]["rate"] for g in collections.values()])
            ),
            both=float(
                np.mean(
                    [g["scores"][label]["both"] / g["n"] for g in collections.values()]
                )
            ),
            interval=reg.interval(draws[:, 0]),
            both_interval=reg.interval(draws[:, 1]),
        )
    comparisons = {}
    for a, b in contrasts():
        name = a + "/" + b
        draws = np.mean(np.asarray(boot[a]) - np.asarray(boot[b]), axis=0)
        terms = [g["comparisons"][name] for g in collections.values()]
        comparisons[name] = dict(
            delta=float(np.mean([x["delta"] for x in terms])),
            both=macro[a]["both"] - macro[b]["both"],
            gains=sum(x["gains"] for x in terms),
            losses=sum(x["losses"] for x in terms),
            interval=reg.interval(draws[:, 0]),
            both_interval=reg.interval(draws[:, 1]),
        )
    return dict(collections=collections, macro=macro, comparisons=comparisons)


def judge(stats):
    decisions = {}
    for a in c.NEW:
        views = {}
        for v in prior.PHYSICAL:
            key = a + "-" + v + "/tied-" + v
            lo = stats["comparisons"][key]["interval"][0]
            worst = min(
                g["comparisons"][key]["delta"] for g in stats["collections"].values()
            )
            views[v] = dict(worst=worst, lower=lo, passes=lo > -0.02 and worst >= -0.03)
        sensitive = (
            stats["comparisons"][a + "-glyph/" + a + "-erased"]["interval"][0] > 0
        )
        decisions[a] = dict(
            views=views,
            question_effect=sensitive,
            passes=sensitive and all(z["passes"] for z in views.values()),
        )
    return decisions


def audit(entries, old):
    collections = {}
    for k in ("all", "without_pretraining_matches"):
        items = entries if k == "all" else [r for r in entries if not r["overlap"]]
        assert len(items) == (512 if k == "all" else 508)
        table = summarize(items)
        for name, part in table["collections"].items():
            for label in prior.LABELS:
                assert (
                    part["scores"][label]
                    == old[k]["collections"][name]["scores"][label]
                )
        for tag in prior.LABELS:
            assert table["macro"][tag] == old[k]["macro"][tag]
        collections[k] = table
    return dict(**collections, decision=judge(collections["all"]))


def main(pin):
    t = perf_counter()
    owner = c.src.bounds(8, False)
    if PUBLIC.exists() or LEDGER.exists():
        raise FileExistsError("Original grades preserved")
    b, cards = c.closed(pin)
    assert sha(free.FREEZE) == b["old"]["free"]
    old = previous(b)
    mark = save_rows(LEDGER, rows(cards, old))
    entries = list(load_rows(LEDGER, mark))
    report = audit(entries, old)
    cost = c.src.receipt(owner, t)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        PUBLIC,
        dict(
            freeze=pin,
            previous=sha(prior.PUBLIC),
            ledger=mark,
            code=sha(__file__),
            documents=len(entries),
            new_records=len(c.NEW) * free.COUNT,
            **report,
            seeds=[SEED + i for i in range(len(prior.r.NAMES))],
            draws=REPEATS,
            cost=cost,
        ),
    )
    print(
        "terminal",
        sha(PUBLIC),
        {k: v["passes"] for k, v in report["decision"].items()},
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
