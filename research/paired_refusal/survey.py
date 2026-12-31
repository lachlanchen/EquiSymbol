"""Identify the same question with one answered and one explicitly unsupported account."""

from collections import Counter, defaultdict
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import sys

from research.answer_address import emit, course, grade
from research.parallel_stories import reserve as earlier, study as stories
from research.stream_camera import render
from . import study as s
from .study import c, orig


PREVIOUS = "d731b8f2292ebd8114b85258acfb9d2b368ca6671ff029918bce7d976d544e4f"
F = "survey/"
IDS = F + "sources.gz"
OLD = "reserve/"


def exact(entry):
    grid = defaultdict(list)
    for item in entry["qa"]:
        q = earlier.canon(item["question"])
        answers = [earlier.canon(v) for v in item["answers"] if earlier.canon(v)]
        grid[q].append(dict(raw_id=item["id"], answers=answers, no=item["no_answer"]))
    return grid


def entries(film, other, mid, counts):
    a, b = exact(film), exact(other)
    for q in sorted(a.keys() & b.keys()):
        counts["common"] += 1
        if not 1 <= len(q) <= 256 or len(a[q]) != 1 or len(b[q]) != 1:
            counts["length_or_ambiguity"] += 1
            continue
        p, t = a[q][0], b[q][0]
        if {p["no"], t["no"]} != {False, True}:
            counts["same_availability"] += 1
            continue
        if any(bool(v["answers"]) == bool(v["no"]) for v in (p, t)):
            counts["flag_conflict"] += 1
            continue
        yield dict(
            question=q, first=p, second=t, key=c.digest("withhold/1/" + mid + "\n" + q)
        )


def cohort(data, stats):
    records = [earlier.index(book) for book in data]
    for mid in sorted(records[0].keys() & records[1].keys()):
        docs = [x[mid] for x in records]
        if any(len(x) != 1 for x in docs):
            stats["ambiguous_films"] += 1
            continue
        a, b = docs[0][0], docs[1][0]
        plots = tuple(earlier.canon(t["plot"]) for t in (a, b))
        if (
            not all(1 <= len(p) <= 4096 for p in plots)
            or plots[0].casefold() == plots[1].casefold()
        ):
            stats["plot_exclusion"] += 1
            continue
        titles = tuple(sorted({earlier.canon(t["title"]).casefold() for t in (a, b)}))
        qs = sorted(entries(a, b, mid, stats), key=lambda q: q["key"])
        if qs:
            stats["before_screen_movies"] += 1
            stats["before_screen_questions"] += len(qs)
            yield dict(
                movie=mid,
                titles=titles,
                plots=plots,
                questions=qs,
                key=c.digest("screen-story/1/" + mid),
            )


def choose(pool, denied, banned, stats):
    titles = set()
    plots = set()
    repeated = set()
    for f in sorted(pool, key=lambda x: x["key"]):
        if f["movie"] in denied:
            stats["overlap"] += 1
            continue
        if not titles.isdisjoint(f["titles"]) or not plots.isdisjoint(f["plots"]):
            stats["duplicated_film"] += 1
            continue
        keep = []
        for q in f["questions"]:
            h = c.identity(q["question"])
            if h in banned:
                stats["question_bank"] += 1
            elif h in repeated:
                stats["duplicate"] += 1
            elif len(keep) == 2:
                stats["additional"] += 1
            else:
                keep.append(q)
                repeated.add(h)
        if keep:
            titles.update(f["titles"])
            plots.update(f["plots"])
            yield f | dict(questions=keep)


def exclusions(data, blocked, trace):
    old = stories.read("reserve", PREVIOUS)
    overlap = {x["movie"] for x in old["roster"]}
    assert len(overlap) == old["films"]
    matched = {
        c.identity(q["question"])
        for f in earlier.extract(*data, Counter())
        for q in f["questions"]
    }
    previous = orig.read("course", orig.read("calibration", s.CAL)["course"])
    fitted = set()
    n = 0
    for _, p, q in orig.rows(previous, course.DIGESTS):
        fitted.add(q)
        n += 1
    assert n == 231446
    d, _ = emit.panels()
    _, dual = grade.bp.sources()
    evals = {c.identity(v["question"]) for v in dual}
    evals.update(c.identity(v["question"]) for v in orig.calc.rows(d, "dev/inputs.gz"))
    for name in ("reading", "coqa", "train", "input"):
        for _, qs in earlier.texts(name):
            for q in qs:
                evals.add(c.identity(q))
    trace["additional_questions"] = dict(
        earlier_both=len(matched),
        training=len(fitted),
        evaluation_and_earlier_sources=len(evals),
    )
    return overlap, matched | fitted | evals | set(map(c.identity, blocked))


def main(plan):
    assert plan == s.PLAN
    source = [
        c.check(stories.W / "source" / (key + "_dev.json"), val)
        for key, val in stories.DATA.items()
    ]
    t, b = s.begin(
        "survey",
        *source,
        s.R / "survey.py",
        stories.R / "reserve.py",
        stories.R / "study.py",
        "research/stream_camera/render.py",
        c.check(*render.FACES["page"][-2:]),
        orig.R / "course.py",
        orig.R / "emit.py",
        orig.R / "grade.py",
        stories.path("reserve"),
    )
    data = [json.loads(p.read_bytes()) for p in source]
    stats = Counter()
    trace = {}
    pool = list(cohort(data, stats))
    denied, blocked = earlier.screen(pool, trace)
    seen, banned = exclusions(data, blocked, trace)
    keep = list(choose(pool, denied, banned, stats))
    pages = []
    for v in keep:
        for x in v["questions"]:
            pages.append(
                dict(
                    id=x["key"],
                    movie=c.digest(v["movie"]),
                    plots=v["plots"],
                    prompt=x["question"],
                )
            )
    assert (
        len({p["id"] for p in pages})
        == len({c.identity(p["prompt"]) for p in pages})
        == len(pages)
    )
    assert not banned.intersection(c.identity(p["prompt"]) for p in pages)
    print("paired films", len(keep), "questions", len(pages), stats, flush=True)
    with TemporaryDirectory(dir=s.W) as tmp:
        work = Path(tmp)
        (work / OLD).mkdir()
        version, photo, items = earlier.render_all(keep, work)
        assert [x["id"] for x in pages] == [o["id"] for o in items]
        for row, entry in zip(pages, items, strict=True):
            assert row["movie"] == entry["movie"]
            row["pictures"] = [entry["page"][k] for k in earlier.NAMES]
            row["request"] = entry["question"]
        c.rows(work / OLD / "sources.gz", pages)
        dst = s.W / F
        assert not dst.exists()
        (work / OLD).rename(dst)
    hashes = {F + k.name: c.sha(k) for k in dst.iterdir()}
    s.finish(
        "survey",
        t,
        b,
        verified=True,
        qualified=len(keep) >= 24,
        old=PREVIOUS,
        questions=len(pages),
        films=len(keep),
        reused=len({p["movie"] for p in pages} & seen),
        census=stats,
        screen=trace,
        chromium=version,
        photos=photo,
        files=hashes,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
