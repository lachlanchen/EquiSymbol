"""Make the full-page visual course and two source-only comparison panels.

No lookup, reading of held labels or model inferences. The same physical cell
measurement runs on the original page crops, the prompts and the public CLI.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
from time import perf_counter
import fitz
import numpy as np

from radial.ilm import ink, paired_learning as learn, point, relation, train_pairs, language
from radial.stream_folio import Glyph, Folio
from research import (
    ilm_biography_optics as optics,
    audit_display_intervals as audit,
    ilm_display_intervals as displayed,
    ilm_display_geometry as corrected,
)
from research.ilm_biography_data import sha, read, write, check, code, pack, unpack

source = optics.source
DIRECTORY = source.ROOT_FOLDER / "pairs"
PUBLIC = source.HOME / "pairs"
PLAN = PUBLIC / "protocol.md"
METHOD = PUBLIC / "method.md"
READY = PUBLIC / "streams.json"
EPOCHS = 24
SEED = 606281

TEMPLATES = (
    ("Find the year for {}.", "Find the name for {}."),
    ("What is the birth year of {}?", "What is the listed name of {}?"),
    ("{}, year of birth?", "{}, name in the book?"),
    ("Which year is given for {}?", "Which name is given for {}?"),
    ("请找出{}的出生年份。", "请找出{}的书中姓名。"),
    ("{}是哪一年出生的？", "{}的名字怎样写？"),
    ("{}的出生年份", "{}的条目名称"),
    ("书中{}的年份是什么？", "书中{}的姓名是什么？"),
    ("When was {} born?", "How is {} listed?"),
    ("{}生于哪一年？", "哪一条是{}的名字？"),
)
FAMILIAR = (0, 7)
LANG = {0: "en", 7: "zh", 8: "en", 9: "zh"}
FIT = tuple(range(8))
STUDY = tuple(LANG)
VIEWS = ("present", "absent", "unnamed", "blank")
MODES = ("independent", "grouped")
KEYS = ("date", "heading")


def questions(entry, training):
    """Order within a training form is present pair, absent pair."""
    subject = entry["query"]
    for form in FIT if training else STUDY:
        for view in VIEWS[:2] if training else VIEWS:
            for i, row in enumerate(TEMPLATES[form]):
                name = entry["negative"] if view == "absent" else subject
                if view == "unnamed":
                    name = " " * len(name)
                q = row.format(name)
                if view == "blank":
                    q = " " * len(q)
                yield form, view, i, q


class Press:
    """Render each distinct original glyph once. Recheck on complete questions."""

    def __init__(self):
        self.eye = language.Input("trained")
        self.crops = {}
        self.samples = {}

    def __call__(self, text, *, compare=False):
        if not 1 <= len(text) <= relation.MAX_QUERY:
            raise ValueError("question width")
        for c in text:
            if c not in self.crops:
                (single,) = self.eye.stream(c).cells
                self.crops[c] = single
                self.samples[c] = ink.measure(single)
        m = ink.bands(np.stack([self.samples[c] for c in text]), np.zeros(len(text), dtype=int))
        token = Folio(tuple(self.crops[c] for c in text)).fingerprint
        if compare:
            real = self.eye.stream(text)
            check(
                real.visual.fingerprint == token and np.array_equal(m, relation.prompt(real.cells)),
                "query pixels",
            )
        return m, token


def targets(loc, view, order):
    if view == "absent":
        return [-2, -2]
    if view != "present":
        raise ValueError("Only positive and negative supervision")
    a = [loc[k]["index"] if loc[k]["hit"] else -1 for k in KEYS]
    return a[::-1] if order else a


def prompts(press, people, locs=None, compare=False):
    ids = []
    mats = []
    y = []
    for j, entry in enumerate(people):
        if locs is not None:
            check(entry["id"] == locs[j]["id"], "target row")
        for form, v, r, text in questions(entry, locs is not None):
            x, key = press(text, compare=compare and j == 0)
            if locs is not None:
                y.append(targets(locs[j], v, r))
            mats.append(x)
            ids.append(dict(id=entry["id"], form=form, view=v, role=KEYS[r], query=key))
    lengths = np.asarray([len(x) for x in mats], np.int32)
    q = np.zeros((len(mats), max(lengths), ink.SIZE), np.uint8)
    for i, x in enumerate(mats):
        q[i, : len(x)] = x
    return ids, q, lengths, np.asarray(y, dtype=np.int64).reshape(-1, 2)


def configuration(data, geometry, proof, plan, method):
    check(sha(PLAN) == plan and sha(METHOD) == method, "pair registration")
    measure = displayed.verified(geometry)
    ref = read(corrected.RECORD)
    check(
        ref["bindings"]["data"] == data
        and sha(audit.OUT) == proof
        and sha(corrected.RECORD) == measure["proof"],
        "optics join",
    )
    record = read(audit.OUT)
    check(
        record["original"] == geometry
        and record["decision"] == measure["decision"]
        and record["implementation"] == sha(Path(audit.__file__)),
        "independent replay",
    )
    tag = measure["decision"]["choice"]
    check(tag in optics.TAGS and record["views"] == 96, "unqualified camera")
    deps = (
        Path(__file__),
        *(Path(m.__file__) for m in (ink, relation, language, point, learn, train_pairs)),
    )
    return dict(
        data=data,
        geometry=geometry,
        proof=proof,
        plan=plan,
        method=method,
        camera=tag,
        display_geometry=measure["proof"],
        superseded=measure["previous"],
        modules={p.name: sha(p) for p in deps},
        forms=code(TEMPLATES),
        width=relation.MAX_QUERY,
        seed=SEED,
        epochs=EPOCHS,
    )


def cached_grid(leaf, image, optical, tag):
    check(leaf == optical["page"] and optics.digest(image.tobytes()) == optical["pixels"], "whole image")
    stamp = optical["cameras"][tag]
    if stamp == "empty":
        return None
    path = optics.FOLDER / f"{leaf}.npz"
    check(sha(path) == optical["address"], "fit geometry")
    with np.load(path, allow_pickle=False) as d:
        boxes = d[stamp + "-boxes"]
        lines = d[stamp + "-lines"]
    check(optics.digest(boxes.tobytes() + lines.tobytes()) == stamp, "grid")
    return boxes, np.unique(lines, return_inverse=True)[1].astype(np.int32)


def field(image, boxes, lines):
    cells = tuple(Glyph.from_image(image.crop(tuple(map(int, b)))) for b in boxes)
    check(len(cells) == len(lines), "physical order")
    return ink.bands(ink.shapes(cells), lines), Folio(cells).fingerprint


def measure(sensor, request, page, optical, tag):
    image = optics.original(page).convert("RGBA")
    pixels = optics.digest(image.tobytes())
    boxes = lines = x = identity = None
    if optical is not None:
        grid = cached_grid(request["page"], image, optical, tag)
        failure = optical["problem"]
        if grid is not None:
            boxes, lines = grid
            x, identity = field(image, boxes, lines)
            failure = None
    else:
        try:
            tape = sensor.stream(image)
        except ValueError as error:
            if str(error) not in {"Too many crops", "Page area", "Page too long", "No glyphs detected"}:
                raise
            failure = str(error)
        else:
            boxes = learn.boxes(tape)
            x, lines = ink.ribbon(tape)
            identity = tape.visual.fingerprint
            failure = None
    return (
        dict(
            photo=pixels,
            width=image.width,
            height=image.height,
            source=identity,
            n=0 if lines is None else len(lines),
            rows=0 if lines is None else int(lines[-1]) + 1,
            problem=failure,
        ),
        x,
        boxes,
        lines,
    )


def file(leaf):
    return DIRECTORY / "streams" / f"{leaf}.npz"


def stored(leaf, receipt, *, training):
    path = file(leaf)
    check(sha(path) == receipt, "input stream")
    with np.load(path, allow_pickle=False) as d:
        x = learn.Prepared(d["page"], d["lines"], d["prompts"], d["sizes"], d["labels"])
        check((len(x.labels) == len(x.sizes)) if training else x.labels.size == 0, "split")
        if training:
            x.check()
        return x, d["boxes"]


def render(request, sensor, page, press, tag, optical, compare, clock):
    t = perf_counter()
    leaf = request["page"]
    check(page.number + 1 == leaf, "leaf")
    meta, x, boxes, lines = measure(sensor, request, page, optical, tag)
    clock["camera"] += perf_counter() - t
    t = perf_counter()
    training = optical is not None
    entries = request["entries" if training else "cases"]
    locs = None if not training else optical["states"][optical["cameras"][tag]]["locations"]
    if training and locs is None:
        raise ValueError("projection missing")
    ids, q, sizes, y = prompts(press, entries, locs, compare)
    clock["requests"] += perf_counter() - t
    t = perf_counter()
    pin = None
    if x is not None:
        path = file(leaf)
        check(not path.exists(), "distinct file")
        if training:
            learn.Prepared(x, lines, q, sizes, y).check()
        np.savez_compressed(path, page=x, lines=lines, boxes=boxes, prompts=q, sizes=sizes, labels=y)
        pin = sha(path)
        if compare:
            second, other = stored(leaf, pin, training=training)
            check(
                np.array_equal(boxes, other)
                and np.array_equal(second.page, x)
                and np.array_equal(second.prompts, q),
                "readback",
            )
    clock["write"] += perf_counter() - t
    return dict(
        **meta,
        page=leaf,
        group=request["group"],
        subjects=[e["id"] for e in entries],
        queries=ids,
        maximum=int(sizes.max()),
        file=pin,
        missing=int((y == -1).sum()),
        bytes=0 if pin is None else file(leaf).stat().st_size,
    )


def index(split):
    check(split in source.LABELS, "split")
    return DIRECTORY / "streams" / (split + ".jsonl.gz")


def schedule(roster, seed=SEED):
    rng = np.random.Generator(np.random.PCG64(seed))
    enrol = [(k, j) for k, row in enumerate(roster) if row["n"] for j in range(len(row["subjects"]))]
    check(enrol, "empty")
    rows = []
    for _ in range(EPOCHS // len(FIT)):
        table = [rng.permutation(FIT).tolist() for _ in enrol]
        for epoch in FIT:
            for z in rng.permutation(len(enrol)):
                k, j = enrol[z]
                rows.append((k, j, table[z][epoch]))
    return rows


def load(pin, split):
    check(sha(READY) == pin, "frozen streams")
    ready = read(READY)
    check(
        ready["config"]
        == configuration(
            **{k: ready["config"][k] for k in ("data", "geometry", "proof", "plan", "method")}
        ),
        "modules",
    )
    f = index(split)
    check(ready["counts"][split]["ledger"] == sha(f), "index")
    records = list(unpack(f))
    if split == "fit":
        check(ready["course"] == code(schedule(records)), "lesson order")
    return ready, records


def run(*pins):
    start = optics.begin()
    config = configuration(*pins)
    check(not READY.exists(), "stream receipt exists")
    (DIRECTORY / "streams").mkdir(exist_ok=False, parents=True)
    press = Press()
    sensor = train_pairs.camera(config["camera"])
    tag = config["camera"]
    totals = {}
    clock = Counter()
    with fitz.open(source.BOOK) as doc:
        for split in source.LABELS:
            book = list(source.inputs(config["data"], split, training=split == "fit"))
            grids = unpack(displayed.PLACES) if split == "fit" else [None] * len(book)
            rows = []
            for i, (p, op) in enumerate(zip(book, grids, strict=True)):
                rows.append(render(p, sensor, doc[p["page"] - 1], press, tag, op, i < 3, clock))
                if i % 40 == 39:
                    print(split, i + 1, len(book), round(perf_counter() - start, 2), flush=True)
            if split == "fit":
                course = schedule(rows)
            path = index(split)
            pack(path, rows)
            check(code(list(unpack(path))) == code(rows), "archive check")
            totals[split] = dict(
                ledger=sha(path),
                pages=len(rows),
                subjects=sum(len(z["subjects"]) for z in rows),
                questions=sum(len(z["queries"]) for z in rows),
                n=sum(z["n"] for z in rows),
                largest=max(z["n"] for z in rows),
                width=max(z["maximum"] for z in rows),
                blank_pages=sum(not z["n"] for z in rows),
                unknown=sum(z["missing"] for z in rows),
                bytes=sum(z["bytes"] for z in rows),
            )
    check(config == configuration(*pins), "input change")
    check([totals[split]["subjects"] for split in source.LABELS] == [1385, 292, 315], "roster")
    metadata = dict(
        config=config,
        course=code(course),
        updates=len(course),
        counts=totals,
        press=len(press.crops),
        timing=clock,
        cost=optics.cost(start),
    )
    write(READY, metadata)
    print(sha(READY), totals)


if __name__ == "__main__":
    run(*sys.argv[1:])
