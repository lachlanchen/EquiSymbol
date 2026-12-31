"""Read the original DuoRC test files only after all development decisions."""

from collections import Counter, defaultdict
from hashlib import sha1
from pathlib import Path
from tempfile import TemporaryDirectory
from subprocess import check_output
from urllib.request import urlopen
import json
import sys
from research.paired_refusal import survey as dev
from research.parallel_stories import study as film, reserve
from research.stream_camera import render
from . import study as s
from .study import c

FILES = {
    "SelfRC": (5023228, "e6965e76ffcf8af906c2dd1b68fc8ada2ad9c5c8"),
    "ParaphraseRC": (10226629, "debf812eec80f47d6d060cd84931a6ab22bdb805"),
}
ORDER = tuple(FILES)
F = "survey/"
IDS = F + "sources.gz"
REV = "f8520942ea5e98e135e1eae0f6851db86d3407d9"


def paths():
    return [s.W / "source" / (k + "_test.json") for k in ORDER]


def release(pin):
    # Check program names as they stood at the installed, verified revision.
    d = c.read(s.path("application"), pin)
    assert d["verified"] and d["matched"] == d["attempts"] == 16
    for k, v in d["bindings"].items():
        assert not Path(k).is_absolute()
        assert c.digest(check_output(["git", "show", d["checkout"] + ":" + k])) == v
    known = s.read("verification", d["control"])
    result = s.read("result", known["result"])
    assert known["optional"] and result["decision"]["optional"]
    assert d["index"] == s.read("fit", result["fit"])["files"]["reader.json"]
    return result["fit"]


def bound(blob, size, git_id):
    if (
        len(blob) != size
        or sha1(("blob " + str(size) + "\0").encode() + blob).hexdigest() != git_id
    ):
        raise ValueError("Unexpected publisher object")
    return blob


def fetch():
    assert tuple(film.DATA) == ORDER and film.SOURCE == REV
    dest = s.W / "source"
    dest.mkdir(exist_ok=True)
    result = []
    for path, (size, oid) in zip(paths(), FILES.values(), strict=True):
        if path.is_file():
            body = path.read_bytes()
        else:
            link = (
                "https://raw.githubusercontent.com/duorc/duorc/"
                + REV
                + "/dataset/"
                + path.name
            )
            with urlopen(link, timeout=120) as response:
                body = response.read(size + 1)
            bound(body, size, oid)
            with path.open("xb") as f:
                f.write(body)
        result.append(json.loads(bound(body, size, oid)))
    return result


def labels_exist(data):
    return all(
        isinstance(q.get("answers"), list) and isinstance(q.get("no_answer"), bool)
        for view in data
        for film in view
        for q in film["qa"]
    )


def remove_seen(pool, history, trace):
    # Invert only the smaller set of prospective overlapping substrings.
    fragments = defaultdict(set)
    for f in pool:
        for p in f["plots"]:
            for run in reserve.substrings(p):
                fragments[run].add(f["movie"])
    hit = set()
    ids = set()
    titles = set()
    exact = set()
    questions = set()
    for edition in history:
        for item in edition:
            ids.add(item["id"])
            titles.add(reserve.canon(item["title"]).casefold())
            p = reserve.canon(item["plot"])
            exact.add(p.casefold())
            for run in reserve.substrings(p):
                if run in fragments:
                    hit.update(fragments[run])
            questions.update(
                c.identity(reserve.canon(q["question"])) for q in item["qa"]
            )
    found = dict(movie=set(), title=set(), plot=set(), fragment=hit)
    for f in pool:
        k = f["movie"]
        if k in ids:
            found["movie"].add(k)
        if titles.intersection(f["titles"]):
            found["title"].add(k)
        if exact.intersection(p.casefold() for p in f["plots"]):
            found["plot"].add(k)
    trace["development"] = {k: len(v) for k, v in found.items()}
    trace["development"]["questions"] = len(questions)
    return set().union(*found.values()), questions


def screen(data, previous, stats, trace):
    pool = list(dev.cohort(data, stats))
    denied, blocks = reserve.screen(pool, trace)
    _, banned = dev.exclusions(previous, blocks, trace)
    extra, reused = remove_seen(pool, previous, trace)
    rejected = denied | extra
    excludes = banned | reused
    valid = list(dev.choose(pool, rejected, excludes, stats))
    stats["valid_films_before_cap"] = len(valid)
    selected = valid[:64]
    assert rejected.isdisjoint(o["movie"] for o in selected)
    assert excludes.isdisjoint(
        c.identity(q["question"]) for o in selected for q in o["questions"]
    )
    return selected


def main(installed):
    previous_files = [
        c.check(film.W / "source" / (k + "_dev.json"), film.DATA[k]) for k in ORDER
    ]
    t, b = s.begin(
        "survey",
        s.R / "survey.py",
        s.path("application"),
        s.first.R / "survey.py",
        film.R / "reserve.py",
        film.R / "study.py",
        "research/stream_camera/render.py",
        c.check(*render.FACES["page"][-2:]),
        s.orig.R / "course.py",
        s.orig.R / "emit.py",
        s.orig.R / "grade.py",
        *previous_files,
    )
    pin = release(installed)
    data = fetch()
    b.update(c.pins(paths()))
    prior = [json.loads(p.read_bytes()) for p in previous_files]
    stats = Counter()
    trace = {}
    valid = labels_exist(data)
    keep = screen(data, prior, stats, trace) if valid else []
    pages = [
        dict(
            id=q["key"],
            movie=c.digest(f["movie"]),
            plots=f["plots"],
            prompt=q["question"],
        )
        for f in keep
        for q in f["questions"]
    ]
    details = dict(
        verified=True,
        installed=installed,
        fit=pin,
        revision=REV,
        labels=valid,
        questions=len(pages),
        films=len(keep),
        qualified=len(keep) >= 24,
        census=stats,
        screen=trace,
        publisher={k: c.sha(p) for k, p in zip(ORDER, paths(), strict=True)},
    )
    if not keep:
        s.finish("survey", t, b, files={}, **details)
        return
    assert (
        len({v["id"] for v in pages})
        == len({c.identity(v["prompt"]) for v in pages})
        == len(pages)
    )
    print("films", len(keep), "questions", len(pages), stats, flush=True)
    with TemporaryDirectory(dir=s.W) as tmp:
        work = Path(tmp)
        (work / dev.OLD).mkdir()
        if len(keep) > 1:
            version, photo, items = reserve.render_all(keep, work)
        else:
            version, photo, items = single(keep[0], work)
        for row, entry in zip(pages, items, strict=True):
            assert row["movie"] == entry["movie"] and row["id"] == entry["id"]
            row["pictures"] = [entry["page"][k] for k in reserve.NAMES]
            row["request"] = entry["question"]
        c.rows(work / dev.OLD / "sources.gz", pages)
        dst = s.W / F
        assert not dst.exists()
        (work / dev.OLD).rename(dst)
    hashes = {F + k.name: c.sha(k) for k in dst.iterdir()}
    s.finish("survey", t, b, files=hashes, chromium=version, photos=photo, **details)


def single(film_record, work):
    # reserve.render_all normally records a displaced third page too. For one
    # eligible film there is no such donor. The two original pages remain valid.
    from zipfile import ZipFile
    from playwright.sync_api import sync_playwright

    frames = []
    cache = {}
    entries = []
    labels = []

    def render_image(value):
        if value not in cache:
            raw, frame, err = render.capture(tab, value)
            cache[value] = None if err is not None else c.digest(raw)
            if cache[value]:
                archive.writestr(cache[value], raw)
                frames.append(dict(png=cache[value], frame=frame))
        return cache[value]

    with sync_playwright() as pw, ZipFile(work / film.INK, "x") as archive:
        browser = pw.chromium.launch(headless=True)
        try:
            version = browser.version
            tab = render.open_face(browser, "page")
            pages = dict(
                zip(reserve.NAMES, map(render_image, film_record["plots"]), strict=True)
            )
            for q in film_record["questions"]:
                meta = dict(id=q["key"], movie=c.digest(film_record["movie"]))
                labels.append(dict(**meta, first=q["first"], second=q["second"]))
                entries.append(
                    dict(**meta, page=pages, question=render_image(q["question"]))
                )
        finally:
            browser.close()
    for k, v in [(film.ENROLL, entries), (film.GOLD, labels), (film.FRAMES, frames)]:
        c.rows(work / k, v)
    return (
        version,
        dict(attempted=len(cache), failed=sum(u is None for u in cache.values())),
        entries,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
