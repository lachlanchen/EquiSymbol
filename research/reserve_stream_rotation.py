"""Reserve an independent drawing permutation intervention on previously seen paragraphs."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from PIL import Image
import numpy as np
from radial.stream_folio import Folio, Glyph
from radial.stream_thumbnail import Thumbnail
from research import (
    reserve_stream_ink_mass as signs,
    grade_stream_glance as grade,
    reserve_stream_swaps as pair,
    prepare_stream_swaps as schedule,
)
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, write, read

run = grade.run
PUBLIC = pair.PUBLIC / "rotation"
PRIVATE = pair.PRIVATE / "rotation"
STORE = PRIVATE / "cases"
PLAN = "afbed9178d1b1b1cfa7f27fa5f4bf9b0539ea2ff2b16c68c1f09b3ef59fbd404"
IMAGES = "d594922fdfcfbbaedd9956c865a578d2e7a39eecfd249693836e7ecd8b4fd99b"
LESSONS = "df4a7f687f62ecfdd0ae75b2c608bf61a4c03328e232b4760f901892a4b7300f"
PARENT = "dcbea60ba51b12860a1b518ba54a50c8f1ddddfb4dbb6256c9de82a0f1319cac"
CODE = (
    "research/reserve_stream_rotation.py",
    "research/reserve_stream_ink_mass.py",
    "research/prepare_stream_oracle.py",
    "research/stream_oracle_data.py",
    *run.BOUND,
)
SOURCE = PUBLIC / "sources.json"
MODES = {"two": 2, "four": 4, "double": 4, "initial": 2}
LANG = ("en", "zh")
ASSETS = ("plates.zip", "trials.gz", "inputs.gz", "answers.gz")


def salt(*xs):
    return sha256(("/".join(("eq-sign-swap2", *map(str, xs)))).encode()).digest()


def canonical(s):
    return "".join(s.casefold().split())


def possible(word, asks):
    seq = canonical(word)
    return bool(seq) and not any(seq in canonical(q) for q in asks)


def spaced(x, y):
    return x[0] > y[1] or y[0] > x[1]


def enrol(row, labels, blocked):
    asks = row["questions"]
    text = row["context"]
    if any(canonical(q) in blocked for q in asks):
        return "previous_question"
    intervals = [grade.primary.earlier.occurrences(text, terms) for terms in labels]
    if any(len(x) != 1 for x in intervals):
        return "ambiguous_span"
    answers = [x[0] for x in intervals]
    if not spaced(*answers):
        return "adjacent"
    if not all(possible(text[a:b], asks) for a, b in answers):
        return "visible"
    spans = answers.copy()
    pattern = r"[A-Za-z]+" if row["language"] == "en" else r"[\u3400-\u4dbf\u4e00-\u9fff]"
    matches = [x.span() for x in re.finditer(pattern, text) if possible(x.group(), asks)]
    for x in sorted(matches, key=lambda s: salt("distractor", row["index"], *s)):
        if all(spaced(x, y) for y in spans):
            spans.append(x)
            if len(spans) == 4:
                break
    if len(spans) != 4:
        return "no_decoys"
    lengths = [b - a for a, b in spans]
    if max(map(len, asks)) + len(text) + max(0, 8 - sum(lengths)) > 960:
        return "too_long"
    return spans


def paragraphs():
    old = grade.primary.old
    assert sha(old.sources.KEY) == read(old.sources.REPORT)["references"]
    entries = old.sources.inputs(old.pictures.data.SOURCES)
    earlier, _ = run.transfer.study.requests(run.RESERVED)
    blocked = {canonical(q) for row in earlier for q in row["questions"]}
    eligible = {k: [] for k in LANG}
    counts = {k: Counter() for k in LANG}
    for row, elem in zip(entries, read(old.sources.KEY), strict=True):
        i = row["index"]
        assert elem["index"] == i
        lang = row["language"]
        result = enrol(row, elem["labels"], blocked)
        if isinstance(result, str):
            counts[lang][result] += 1
        else:
            counts[lang]["eligible"] += 1
            eligible[lang].append((i, result))
    for seq in eligible.values():
        seq.sort(key=lambda p: salt("article", p[0]))
    assert sum(sum(t.values()) for t in counts.values()) == 513
    return eligible, counts


def originals():
    # Read the already sealed individual paths directly in the publisher archive.
    info = signs.verify(IMAGES)
    src = signs.src
    signs.src.authorize(signs.base.ORACLE)
    bank = []
    with ZipFile(src.LOCAL / "HUST-OBC.zip") as z:
        index = src.members(z)
        for r in load_rows(signs.DATA / "selection.jsonl.gz", info["files"]["selection.jsonl.gz"]):
            assert r["index"] == len(bank) + 1024 and r["category"] is None
            raw = z.read(index[r["path"]])
            x, code, _, _ = src.shape(raw)
            assert (
                src.digest(raw) == r["sha256"]
                and src.digest(x) == r["normalized"]
                and src.digest(code) == r["outline"]
            )
            bank.append(Glyph.from_image(Image.fromarray(255 - x).convert("RGBA")).anonymous())
    assert len(bank) == len({g.digest for g in bank}) == 1024
    return bank


def distinct(camera):
    schedule.verify(LESSONS)
    bank = originals()
    marks = camera(bank)
    assert np.array_equal(marks, Thumbnail(compiled=False)(bank))
    fields = [np.load(schedule.STORE / "bank.npy", mmap_mode="r", allow_pickle=False)]
    fresh, detail = pair.unique(marks, fields)
    # The compiled bank excludes training duplicates. Screen all originals too.
    earlier = set(map(bytes, pair.plate_images()))
    keep = [i for i in fresh.tolist() if bytes(marks[i]) not in earlier]
    detail.update(after_all_illustrations=len(keep))
    return [bank[i] for i in keep], detail


def plan(spans, mode, turn, pictures):
    if not 0 <= turn < MODES[mode] or len(pictures) != 8 or len(spans) != 4:
        raise ValueError("Incomplete rotation")
    active = sorted(range(MODES[mode]), key=spans.__getitem__)
    for place, role in enumerate(active):
        i, j = spans[role]
        symbol = (place + turn) % len(active)
        tile = [pictures[symbol]]
        if mode == "double":
            tile.append(pictures[4 + symbol])
        yield role, i, i + 1 if mode == "initial" else j, tile


def revised(page, spans, mode, turn, pictures):
    out = []
    boundary = [None] * 4
    cursor = 0
    for role, begin, end, tile in plan(spans, mode, turn, pictures):
        assert cursor <= begin < end <= len(page)
        out.extend(page[cursor:begin])
        a = len(out)
        out.extend(tile)
        b = len(out) + (spans[role][1] - end)
        boundary[role] = (a, b)
        cursor = end
    out.extend(page[cursor:])
    return out, boundary


def mixed(doc, prepared, joint):
    group = prepared[6 * doc + 2 : 6 * doc + 4]
    assert len(group) == 2 and all(r["view"] == "mixed" for r in group)
    (q, p), (u, z) = (run.previous.earlier.cases.case(joint, r) for r in group)
    assert p == z
    return q.strip_labels(), u.strip_labels(), p.strip_labels()


def bind():
    if sha(PUBLIC / "design.md") != PLAN or sha(run.FREEZE) != PARENT or not __debug__:
        raise ValueError("Need the pre-registered materials")
    assert sha(signs.OUT) == IMAGES and sha(schedule.REPORT) == LESSONS
    return dict(
        method=PLAN, pictures=IMAGES, lessons=LESSONS, old=PARENT, files={k: sha(k) for k in CODE}
    )


def page(ids, bank):
    return Folio(tuple(bank[i] for i in ids))


def generate(d):
    camera = Thumbnail(compiled=True)
    images, detail = distinct(camera)
    pool, counts = paragraphs()
    print("images", detail, "passages", counts, flush=True)
    cap = min(64, len(images) // 16)
    enrolled = {k: min(cap, len(pool[k])) for k in LANG}
    if min(enrolled.values()) < 24:
        return dict(qualified=False, images=detail, paragraphs=counts, selected=enrolled, files={})
    _, joint = run.lexicon()
    prepared = run.previous.inputs()
    collector = run.extra.Palette()
    inputs = []
    labels = []
    cases = []
    printed = set()
    hashed = set()
    offset = 0
    empty = run.transfer.study.BLANK.anonymous()
    (blank,) = collector.add(Folio((empty,)))
    for lang in LANG:
        for doc, spans in pool[lang][: enrolled[lang]]:
            first, second, source = mixed(doc, prepared, joint)
            assert max(map(len, (first, second))) + len(source) <= 960
            original = collector.add(source)
            printed.update(original)
            prompts = [collector.add(q) for q in (first, second)]
            assert prompts[0] != prompts[1]
            for p in prompts:
                printed.update(p)
            tiles = collector.add(Folio(tuple(images[offset : offset + 8])))
            offset += 8
            hashed.update(tiles)
            group = len(cases)
            cases.append(
                dict(
                    group=group,
                    lang=lang,
                    doc=doc,
                    source=original,
                    asks=prompts,
                    tiles=tiles,
                    spans=spans,
                )
            )
            for mode, n in MODES.items():
                for turn in range(n):
                    frame, sites = revised(original, spans, mode, turn, tiles)
                    for slot, ask in enumerate(prompts):
                        for erased in (0, 1):
                            q = ask if not erased else [blank] * len(ask)
                            assert len(q) + len(frame) <= 960
                            key = len(inputs)
                            inputs.append(dict(index=key, q=q, p=frame))
                            a, b = sites[slot]
                            labels.append(
                                dict(
                                    index=key,
                                    group=group,
                                    lang=lang,
                                    slot=slot,
                                    mode=mode,
                                    turn=turn,
                                    erased=erased,
                                    start=a,
                                    end=b,
                                    target=frame[a:b],
                                )
                            )
    assert len(cases) * 48 == len(inputs) == len(labels)
    assert printed.isdisjoint(hashed) and len(hashed) == len(cases) * 8
    assert len(collector.cells) < 32769
    keys = list(map(bytes, camera(collector.cells)))
    assert {keys[i] for i in printed}.isdisjoint(keys[i] for i in hashed)
    assert len(set(keys[i] for i in hashed)) == len(hashed)
    collector.export(d / "plates.zip")
    with ZipFile(d / "plates.zip") as z:
        assert run.extra.restore(z) == collector.cells
    save_rows(d / "trials.gz", cases)
    save_rows(d / "inputs.gz", inputs)
    save_rows(d / "answers.gz", labels)
    return dict(
        qualified=True,
        images=detail,
        paragraphs=counts,
        selected=enrolled,
        requests=len(inputs),
        total_cells=sum(len(r["p"]) + len(r["q"]) for r in inputs),
        films=2 * sum(MODES.values()) * len(cases),
        plates=len(hashed),
        files={k: sha(d / k) for k in ASSETS},
    )


def main(pin):
    start = perf_counter()
    root = cpu()
    bindings = bind()
    if pin != PLAN or STORE.exists() or SOURCE.exists():
        raise ValueError("Use original protocol and keep first projection")
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=PRIVATE) as tmp:
        d = Path(tmp) / "converted"
        d.mkdir()
        result = generate(d)
        cost = receipt(root, start)
        assert cost["swap_bytes"] == 0 and bind() == bindings
        d.rename(STORE)
    write(SOURCE, dict(**result, cost=cost, bindings=bindings))
    print(sha(SOURCE), result["selected"], cost, flush=True)


def verify(pin):
    if not pin or sha(SOURCE) != pin:
        raise ValueError("Missing reservation")
    s = read(SOURCE)
    assert s["qualified"] and s["bindings"] == bind()
    assert s["files"] == {k: sha(STORE / k) for k in ASSETS}
    return s


def inputs(pin):
    info = verify(pin)
    with ZipFile(STORE / "plates.zip") as z:
        palette = run.extra.restore(z)
    n = 0
    for r in load_rows(STORE / "inputs.gz", info["files"]["inputs.gz"]):
        assert r["index"] == n
        q, p = (page(r[k], palette) for k in ("q", "p"))
        yield dict(index=n, sizes=[len(q), len(p)], q_pixels=q.fingerprint, p_pixels=p.fingerprint), q, p
        n += 1
    assert n == info["requests"]


if __name__ == "__main__":
    main(*sys.argv[1:])
