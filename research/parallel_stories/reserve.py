"""Choose pairs by identity and screen local training strings, then print them."""

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from unicodedata import normalize
import sys
import json

from research.stream_camera import render
from research.continuing_ink import study as old
from . import study as s
from .study import c

PRIOR = "3f00df80f3d90b4ab39a0b2ef99473b94f169b64b1a3c7328d542f3bc0d6cd21"
READING = "16eacba1cee04440a381f09bc54db4fb52d51c9d86e71c5edd8548696c2b98c4"
STORIES = "bbb6a9fa4046fa155e1945c41f54d5aa4fea26a1388feb0cf33ab7429b9371fb"
NAMES = ("first", "second")


def canon(raw):
    return " ".join(normalize("NFC", raw).split())


def substrings(raw):
    seq = "".join(x for x in canon(raw).casefold() if x.isalnum())
    return (seq[i : i + 47] for i in range(len(seq) - 46))


def index(dataset):
    movies = defaultdict(list)
    for x in dataset:
        movies[x["id"]].append(x)
    return movies


def unique(row):
    out = defaultdict(list)
    for r in row["qa"]:
        answers = [canon(a) for a in r["answers"] if canon(a)]
        out[canon(r["question"])].append(
            dict(raw_id=r["id"], answers=answers if not r["no_answer"] else [])
        )
    return out


def extract(a, b, counts):
    versions = index(a), index(b)
    common = sorted(versions[0].keys() & versions[1].keys())
    for mid in common:
        assert isinstance(mid, str)
        counts["shared_ids"] += 1
        left, right = (x[mid] for x in versions)
        if len(left) != 1 or len(right) != 1:
            counts["movie_nonunique"] += 1
            continue
        a, b = left[0], right[0]
        plots = tuple(canon(t["plot"]) for t in (a, b))
        titles = tuple(sorted({canon(t["title"]).casefold() for t in (a, b)}))
        if min(map(len, plots)) < 1 or plots[0].casefold() == plots[1].casefold():
            counts["plot_missing_or_same"] += 1
            continue
        if max(map(len, plots)) > 4096:
            counts["plot_length"] += 1
            continue
        x, y = unique(a), unique(b)
        counts["possible_films"] += 1
        qa = []
        for q in sorted(x.keys() & y.keys()):
            counts["matching_questions"] += 1
            if len(x[q]) != 1 or len(y[q]) != 1:
                counts["ambiguous"] += 1
            elif not 0 < len(q) <= 256:
                counts["question_length"] += 1
            elif not (x[q][0]["answers"] and y[q][0]["answers"]):
                counts["unanswerable"] += 1
            else:
                qa.append(
                    dict(
                        question=q,
                        first=x[q][0],
                        second=y[q][0],
                        key=c.digest("screen-question/1/" + mid + "\n" + q),
                    )
                )
        if qa:
            counts["before_screen_movies"] += 1
            counts["before_screen_questions"] += len(qa)
            yield dict(
                movie=mid,
                titles=titles,
                plots=plots,
                questions=sorted(qa, key=lambda x: x["key"]),
                key=c.digest("screen-story/1/" + mid),
            )


def texts(name):
    if name == "reading":
        for r in c.consume(c.HOME / "reading-transfer/cohort/rows.jsonl.gz", READING):
            yield r["passage"], [r["question"]]
    elif name == "coqa":
        for r in c.consume(c.HOME / "turn-memory/stories.jsonl.gz", STORIES):
            yield r["story"], [x["input_text"] for x in r["questions"]]
    else:
        src = old.read("source", PRIOR)
        for x in old.records(src, "sources/" + name + ".jsonl.gz"):
            yield x["passage"], [x["question"]]


def screen(pool, log):
    requested = {z["question"].casefold() for film in pool for z in film["questions"]}
    index = defaultdict(set)
    for row in pool:
        for plot in row["plots"]:
            for t in substrings(plot):
                index[t].add(row["movie"])
    excluded = set()
    repeats = set()
    for name in ("reading", "coqa", "train", "input"):
        seen = set()
        duplicated = set()
        hit = set()
        n = 0
        for p, queries in texts(name):
            n += len(queries)
            for q in queries:
                t = canon(q).casefold()
                if t in requested:
                    duplicated.add(t)
            if p in seen:
                continue
            seen.add(p)
            for t in substrings(p):
                if t in index:
                    hit.update(index[t])
        log[name] = dict(
            distinct_sources=len(seen),
            questions=n,
            films=len(hit),
            overlapping_questions=len(duplicated),
        )
        excluded.update(hit)
        repeats.update(duplicated)
    return excluded, repeats


def pick(pool, denied, banned, stats):
    titles = set()
    plots = set()
    used = set()
    films = 0
    for r in sorted(pool, key=lambda r: r["key"]):
        if r["movie"] in denied:
            stats["plot_overlap"] += 1
            continue
        if not titles.isdisjoint(r["titles"]) or not plots.isdisjoint(r["plots"]):
            stats["duplicated_film"] += 1
            continue
        if films >= 64:
            stats["beyond_limit"] += 1
            continue
        qs = []
        for q in r["questions"]:
            lowered = q["question"].casefold()
            if lowered in banned:
                stats["in_question_bank"] += 1
            elif lowered in used:
                stats["earlier_question"] += 1
            elif len(qs) == 2:
                stats["beyond_two"] += 1
            else:
                qs.append(q)
                used.add(lowered)
        if not qs:
            continue
        films += 1
        titles.update(r["titles"])
        plots.update(r["plots"])
        yield r | dict(questions=qs)


def render_all(picked, root):
    from playwright.sync_api import sync_playwright

    seen = {}
    layout = []
    entries = []
    targets = []
    counter = Counter()
    with sync_playwright() as engine, ZipFile(root / s.INK, "x") as z:
        b = engine.chromium.launch(headless=True)
        try:
            version = b.version
            page = render.open_face(b, "page")

            def site(value):
                if value in seen:
                    return seen[value]
                data, frame, err = render.capture(page, value)
                key = None
                if err is None:
                    key = c.digest(data)
                    z.writestr(key, data)
                    layout.append(dict(png=key, frame=frame))
                counter["attempted"] += 1
                counter["failed"] += int(err is not None)
                seen[value] = key
                return key

            for j, film in enumerate(picked):
                pair = dict(zip(NAMES, map(site, film["plots"]), strict=True))
                m = film["movie"]
                donor = picked[(j + 1) % len(picked)]
                assert donor["movie"] != m
                displaced = site(donor["plots"][1])
                for row in film["questions"]:
                    title = c.digest(m)
                    entry = dict(
                        i=len(entries),
                        id=row["key"],
                        movie=title,
                        rank=film["key"],
                        donor=c.digest(donor["movie"]),
                        question=site(row["question"]),
                        page=pair | dict(displaced=displaced),
                    )
                    entries.append(entry)
                    targets.append(
                        dict(
                            id=row["key"],
                            movie=title,
                            first=row["first"],
                            second=row["second"],
                        )
                    )
        finally:
            b.close()
    assert len(seen) == counter["attempted"]
    for name, data in ((s.GOLD, targets), (s.ENROLL, entries), (s.FRAMES, layout)):
        c.rows(root / name, data)
    return version, counter, entries


def main(pin):
    assert pin == s.PLAN
    deps = [
        c.check(s.W / "source" / (name + "_dev.json"), h) for name, h in s.DATA.items()
    ]
    start = s.start(
        "reserve",
        *deps,
        s.R / "reserve.py",
        old.path("source"),
        "research/stream_camera/render.py",
        c.check(*render.FACES["page"][-2:]),
    )
    stats = Counter()
    traces = {}
    pool = list(extract(*(json.loads(p.read_bytes()) for p in deps), stats))
    screen_ids, banned = screen(pool, traces)
    chosen = list(pick(pool, screen_ids, banned, stats))
    print(stats, len(chosen), traces, flush=True)
    if len(chosen) < 2:
        s.finish(
            "reserve",
            start,
            source=s.SOURCE,
            screen=traces,
            census=stats,
            films=len(chosen),
            qualified=False,
        )
        return
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp)
        (root / "reserve").mkdir()
        version, pictures, roster = render_all(chosen, root)
        directory = s.W / "reserve"
        assert not directory.exists()
        (root / "reserve").rename(directory)
    files = {k: c.sha(s.W / k) for k in (s.GOLD, s.ENROLL, s.FRAMES, s.INK)}
    s.finish(
        "reserve",
        start,
        source=s.SOURCE,
        files=files,
        screen=traces,
        census=stats,
        films=len(chosen),
        questions=len(roster),
        roster=roster,
        qualified=len(chosen) >= 24,
        chromium=version,
        pictures=pictures,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
