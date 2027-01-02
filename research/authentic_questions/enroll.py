"""Compile real questions for the continuation and a separate comparison panel.

No generated question or answer. Keep the pre-existing course and reconstitute
its field checksums before using any of its rows for rehearsal.
"""

from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
import sys
import tarfile
from zipfile import ZipFile, ZipInfo
import numpy as np
from research.open_reading import corpus, reserve
from research.evidence_pass import sources as ep
from research.column_reading import project as library
from research.answer_runs import lessons, course
from research.following_ink import batches
from . import study as s
from .study import c, previous

PUB = Path(".local/native-glyph-v1/grounded-reading-sources")
DATA = {
    "dureader.tar.gz": "058e5320f762aaeff6b39008c412a83e0d1f66845f38f930c5cf104564a51b2d",
    "dureader-dev.json": "eda029d96334a413a5b58d003b318cb84a8a81ce09280de7f9ea82b1c4999006",
    "dureader-train.json": "137e65191e2f0895d0b3ae8a2af2387b2aa2342642476a616287e150740016ce",
}
SELECTION = "questions.jsonl.gz"
REF = "references.jsonl.gz"
IMAGES = "pages.zip"
CODE = [
    s.R / "enroll.py",
    library.s.R / "study.py",
    library.s.R / "project.py",
    "research/open_reading/reserve.py",
]


def rank(group, key):
    return c.digest("authentic-30270430/" + group + "/" + key)


def robust(split):
    if split not in ("train", "dev"):
        raise ValueError("Unknown file")
    name = "dureader-" + split + ".json"
    original = PUB / "dureader.tar.gz"
    with tarfile.open(c.check(original, DATA[original.name]), "r:gz") as z:
        blob = z.extractfile(f"dureader_robust-data/{split}.json").read()
        assert c.digest(blob) == DATA[name] and (PUB / name).read_bytes() == blob
    for i, item in enumerate(c.read(PUB / name, DATA[name])["data"]):
        for j, para in enumerate(item["paragraphs"]):
            for k, question in enumerate(para["qas"]):
                yield (
                    (i, j, k),
                    item.get("title") or para.get("title"),
                    para["context"],
                    question,
                )


def fields(seq):
    return {corpus.signature(e[k]) for e in seq for k in ("p", "q")}


def screen(seq):
    return lessons.Exclude({v["group"] for v in seq}, fields(seq))


def check_first(rows, rec):
    assert len(rows) == rec["train"]["lines"] + rec["calibration"]["lines"]
    for i, (v, w) in enumerate(
        zip(rows, previous.rows(rec, course.ROSTER), strict=True)
    ):
        assert i == w["index"] and v["uid"] == w["uid"]
        assert v["domain"] == w["domain"] and v["yes"] == w["positive"]
        assert v["rank"] == w["rank"] and v["calibration"] == w["calibration"]
        for k, key in [
            ("group", "group"),
            ("p", "source"),
            ("q", "question"),
            ("answer", "target"),
        ]:
            assert c.digest(v[k]) == w[key]
    return [x for x in rows if not x["calibration"]], [
        x for x in rows if x["calibration"]
    ]


def new_split(old, portal):
    check = Counter()
    original = {
        v["uid"]: v["group"]
        for v in ep.s.rows(portal, ep.INPUTS)
        if v["source"] == "external"
    }
    assert len(original) == 256
    pool = []
    used = []
    for address, title, page, q in lessons.origin.official("zh", "dev"):
        key = corpus.signature(title or "") or corpus.signature(page)
        v = ep.surface(q, page, str(address), key, "zh", "external", check)
        if v is None:
            continue
        if v["uid"] in original:
            assert ep.rank("article", v["group"]) == original.pop(v["uid"])
            used.append(v)
        else:
            pool.append(v)
    assert not original and len(used) == 256
    guard = screen(used)
    fit = screen(old)
    excluded = Counter()
    out = []
    names = set()
    counts = Counter()
    for v in sorted(pool, key=lambda y: rank("next", y["uid"])):
        reason = guard.reason(v)
        if reason:
            excluded["previous_" + reason] += 1
            continue
        reason = fit.reason(v)
        if reason:
            excluded["fit_" + reason] += 1
            continue
        if v["group"] in names:
            excluded["same_group"] += 1
            continue
        if counts[v["yes"]] >= 128:
            excluded["quota"] += 1
            continue
        counts[v["yes"]] += 1
        names.add(v["group"])
        out.append(v)
    assert len(out) + sum(excluded.values()) == len(pool)
    return out, dict(
        checked=dict(check),
        prior=len(used),
        excluded=dict(excluded),
        positive=counts[True],
        negative=counts[False],
        total=len(out),
        qualified=min(counts[True], counts[False]) >= 80,
    )


def guard_inputs(cal, library_doc):
    # Use untruncated fields as well as prepared surfaces when checking overlap.
    guard = lessons.withheld()
    titles = set(guard.titles)
    refs = set(guard.fields)
    for x in cal:
        titles.add(x["group"])
    refs.update(fields(cal))
    publication = list(library.s.rows(library_doc, library.BOOK))
    assert len(publication) == 36
    for row in publication:
        refs.update(
            corpus.signature(text) for text in [row["typed"], *row["questions"]]
        )
    for sample in [robust("dev"), lessons.origin.official("zh", "dev")]:
        for _, title, p, v in sample:
            titles.add(lessons.field(title) or corpus.signature(p))
            refs.update(
                corpus.signature(x)
                for x in (
                    p,
                    v["question"],
                    corpus.clean(p),
                    corpus.clean(v["question"]),
                )
            )
    return lessons.Exclude(titles, refs)


def positives(ink, guard, already):
    selected = []
    counts = Counter()

    def priority(v):
        return rank("robust", v["uid"])

    for addr, title, p, q in robust("train"):
        v = ep.surface(
            dict(q, is_impossible=False),
            p,
            str(addr),
            lessons.field(title) or corpus.signature(p),
            "zh",
            "robust",
            counts,
        )
        if not v:
            continue
        w = next(
            (
                a
                for a in v["gold"]
                if 1 <= len(a) <= corpus.SPAN
                and a in v["p"]
                and all(k in ink.destination for k in a)
            ),
            None,
        )
        if not w:
            counts["unwritable"] += 1
            continue
        why = guard.reason(v)
        if why:
            counts["excluded_" + why] += 1
            continue
        # Encode as a Chinese web question, recording the separate domain below.
        selected.append(
            dict(v, domain="checklist", calibration=False, rank=priority(v), answer=w)
        )
    result = []
    pairs = set((x["p"], x["q"]) for x in already)
    for x in sorted(selected, key=priority):
        pair = x["p"], x["q"]
        if pair in pairs:
            counts["duplicate"] += 1
            continue
        if len(result) >= 12288:
            counts["beyond"] += 1
            continue
        pairs.add(pair)
        result.append(x)
    counts["selected"] = len(result)
    return result, dict(counts)


def paint(entries, stream, rows, refs):
    done = set()
    errors = 0
    with ZipFile(stream, "w") as z:

        def picture(text):
            nonlocal errors
            try:
                blob = reserve.print_page(text, "zh")
            except (OSError, ValueError):
                errors += 1
                return None
            h = c.digest(blob)
            if h not in done:
                done.add(h)
                z.writestr(ZipInfo(h + ".png"), blob)
            return h

        for i, v in enumerate(entries):
            r = dict(
                index=i,
                uid=v["uid"],
                group=rank("group", v["group"]),
                p=picture(v["p"]),
                q=picture(v["q"]),
            )
            rows.append(r)
            refs.append(dict(**r, yes=v["yes"], gold=v["gold"]))
    return errors


def main(plan, fit_pin, directory_pin):
    assert plan == s.PROTOCOL and fit_pin == s.COURSE and directory_pin == s.DIRECTORY
    start, b = s.begin(
        "course",
        *CODE,
        c.check(previous.path("course"), fit_pin),
        c.check(library.s.path("projection"), directory_pin),
        c.check(ep.s.path("reservation"), s.FIRST),
    )
    first = previous.read("course", fit_pin)
    assert lessons.publisher() == first["inputs"]
    earlier = ep.s.read("reservation", s.FIRST)
    directory = library.s.read("projection", directory_pin)
    tape = course.tapes()
    rows, _ = lessons.population(tape.ink)
    old, held = check_first(rows, first)
    print("original", len(old), len(held), flush=True)
    targets, panel = new_split(old + held, earlier)
    print("second", panel, flush=True)
    lessons.Exclude.bad_field.cache_clear()
    guard = guard_inputs(held, directory)
    pool = defaultdict(list)
    for x in old:
        pool[x["domain"]].append(x)
    replay = []
    counts = {}
    for name in lessons.LIMIT:
        ordered = sorted(pool[name], key=lambda x: rank(name, x["uid"]))
        # The previous calibration excludes old course matches by design.
        picked = [v for v in ordered if not guard.reason(v)][:3072]
        counts[name] = dict(count=len(picked), positive=sum(x["yes"] for x in picked))
        replay.extend(picked)
    added, fresh = positives(tape.ink, guard, old)
    print("added", fresh, "review", counts, flush=True)
    lesson = replay + added + held
    assert (
        added
        and replay
        and held
        and not any(guard.reason(x) for x in lesson if not x["calibration"])
    )
    protected = screen(lesson)
    assert all(not protected.reason(v) for v in targets)
    ix, buffer, addresses, total, checks = course.project(tape, lesson)
    assert len(addresses) == len({w["uid"] for w in addresses})
    for j in range(len(replay), len(replay) + len(added)):
        addresses[j]["domain"] = "robust"
        ix[j, 5] = len(lessons.LIMIT)
    assert total["calibration"] == first["calibration"] and total["train"][
        "lines"
    ] == len(replay) + len(added)
    assert {z["group"] for z in addresses if z["calibration"]}.isdisjoint(
        {z["group"] for z in addresses if not z["calibration"]}
    )
    assert len(addresses) == len({(z["source"], z["question"]) for z in addresses})
    longest = int((ix[:, 2] + ix[:, 3] - 1).max())
    assert longest <= 1152
    files = {}
    for k, x in ((course.INDEX, ix), (course.STORE, buffer)):
        files[k] = c.install(s.W / k, lambda f: f.write(x.tobytes()))
    files[course.ROSTER] = c.rows(s.W / course.ROSTER, addresses)
    pictures = []
    refs = []
    issues = []
    files[IMAGES] = c.install(
        s.W / IMAGES, lambda f: issues.append(paint(targets, f, pictures, refs))
    )
    assert len(issues) == 1 and len(refs) == len(pictures) == panel["total"]
    files[SELECTION] = c.rows(s.W / SELECTION, pictures)
    files[REF] = c.rows(s.W / REF, refs)
    _, plan = batches.schedule(ix, course.CAP)
    s.finish(
        "course",
        start,
        b,
        original=fit_pin,
        directory=directory_pin,
        earlier=s.FIRST,
        robust=DATA,
        guard=guard.dimensions(),
        checks=checks,
        fresh=fresh,
        replay=counts,
        files=files,
        cap=course.CAP,
        steps=len(plan),
        max_width=longest,
        panel=panel,
        missing_images=issues[0],
        **total,
    )


def restore(doc):
    ix = np.fromfile(s.file(doc, course.INDEX), dtype="<i4").reshape(-1, 6)
    data = np.fromfile(s.file(doc, course.STORE), dtype="<i4")
    assert ix[:, 2:4].sum() == len(data) and np.all(np.diff(ix[:, 0]) > 0)
    return ix, data


if __name__ == "__main__":
    main(*sys.argv[1:])
