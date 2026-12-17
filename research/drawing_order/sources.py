"""Build the new input strips and recover the training-only future pictures."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
from radial.stream_edition import CAPTIONS, portfolio
from research.glyph_composition import articles as a, source as d, material as m, learn as fit
from research import enroll_ilm_singles as forms
from research.glyph_law.inputs import bounds
from research.question_change import paths as check
from research.emit_stream_inline import receipt
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha
from .questions import PROMPTS

PUBLIC = d.OUT.parent / "drawing-order"
HOME = d.HOME.parent / "drawing-order"
CODE = Path("research/drawing_order")
RULE = "7a32ade969f707b8b39d3d39f16a5f7988c80f6497ba59c2e3e4e71ac926b175"
ASK = "a444f02b67c6c9e3d53859b035ebefded96d18727f49f226bab4b5d7ec35c2d5"
ORIGINAL = "dc8eb1a4c72bd6efc1b2bd480f15efa501d906d4a90000aae3f876dde1188665"
TRIAL = "b981836811070bfb2ff111d308de68a6ad0500cda1e19ee1c43f045878ec00e1"
RELEASE = "4dd3398aedde859450f08279fa97ba741172780a70f7a3b79a1c8fe560a96941"
GRADE = "8eebda985ca1c1c3392478d866b6b5693388cfb75c6160eb14dbd698359bf60d"
RESULT = "e60a1d0cbde45967fe351b3c57bc659e23d31625b234e6078434b33282a16e42"
INPUT = "8791eca59af307efad57a8c3cac24bada792454e7cf3c710ef476e8970c449d5"
OUT = PUBLIC / "course.json"
X = HOME / "pictured.jsonl.gz"
Y = HOME / "drawings.npz"
LIMIT = 6


def binding():
    check.check(PUBLIC / "protocol.md", RULE)
    check.check(CODE / "questions.py", ASK)
    a.verify(INPUT)
    for f, p in (
        ("trial", TRIAL),
        ("combined", ORIGINAL),
        ("writing", RELEASE),
        ("grading", GRADE),
        ("result", RESULT),
    ):
        check.check(d.OUT / (f + ".json"), p)
    return dict(
        policy=RULE,
        request=ASK,
        combined=ORIGINAL,
        trial=TRIAL,
        release=RELEASE,
        grade=GRADE,
        result=RESULT,
        initial_inputs=INPUT,
        course=fit.binding(),
        programs={
            str(k): sha(k)
            for k in (
                CODE / "sources.py",
                CODE / "__init__.py",
                "research/enroll_ilm_singles.py",
                "radial/stream_edition.py",
                "research/glyph_composition/articles.py",
                "research/glyph_composition/dictionary.py",
                "research/glyph_composition/new_pages.py",
            )
        },
    )


def forecast(records, events, flat, threshold):
    """Return the position of every appearance and the local identity of each future drawing.

    No special question parser or answers from another edition enter this target.
    """
    slots = []
    roles = []
    targets = []
    intersections = Counter()
    for offset, b, _, n, t, task in records:
        page = flat[offset : offset + n]
        active = np.flatnonzero(page > threshold)
        ids, lookup = np.unique(page[active], return_inverse=True)
        issued = []
        for width, k, single, hits in events[b : b + t]:
            if width == 1:
                if single > threshold:
                    issued.append(single)
            elif width > 1:
                if hits <= 0:
                    raise ValueError("Span does not occur in input")
                part = page[k : k + width]
                issued.extend(part[part > threshold])
        if len(issued) > LIMIT:
            raise ValueError("Target exceeds registration")
        wanted = np.searchsorted(ids, issued)
        assert np.array_equal(ids[wanted], issued)
        slots.append(active)
        roles.append(lookup)
        targets.append(wanted)
        intersections[int(task), len(issued)] += 1

    def pad(values, width):
        grid = np.full((len(values), width), -1, dtype=np.int32)
        for i, row in enumerate(values):
            grid[i, : len(row)] = row
        return grid

    size = max(map(len, slots))
    data = dict(positions=pad(slots, size), classes=pad(roles, size), future=pad(targets, LIMIT))
    return data, dict(
        examples=len(records),
        max_positions=size,
        physical_cells=sum(map(len, slots)),
        target_drawings=sum(map(len, targets)),
        rows_with_multiple_choices=int(sum(len(np.unique(z)) >= 2 for z in roles)),
        rows_with_targets=sum(bool(len(x)) for x in targets),
        by_task_and_width={str(k): v for k, v in sorted(intersections.items())},
    )


def source_only(old, projection, lookup):
    """Project only the original question arguments from the already completed task."""
    title = projection["head"]
    base = lookup.lookup(title)
    assert base.head == title
    figures = portfolio(replace(base, pictures=tuple(projection["items"])))
    pair = [figures[j]["stage"] for j in projection["order"]]
    assert len(pair) == 2 and pair[0] != pair[1]
    for t, req in enumerate(old["questions"]):
        language, reverse = divmod(t, 2)
        f = req["form"]
        s, u = (CAPTIONS[k][language] for k in pair[:: 1 - 2 * reverse])
        kwargs = dict(c=title, a=s, b=u)
        original = forms.FORMS[language][f].format(**kwargs)
        assert a.new.prior.h(original) == req["question"]
        yield PROMPTS[language][f].format(**kwargs)


def generate(src, stats):
    raw = a.new.checked(a.FRESH)
    keys = load_rows(a.new.KEY, raw["labels"])
    _, _, seen, more = a.mix.exposure()
    unique = set()
    h = a.new.prior.h
    with a.new.stream_shelf.reader() as shelf:
        for j, (record, projection) in enumerate(zip(a.new.requests(a.FRESH), keys, strict=True)):
            assert record["ordinal"] == projection["ordinal"] and record["split"] == projection["split"]
            for t, text in enumerate(source_only(record, projection, shelf)):
                orig = record["questions"][t]
                prompt = src.paper(text)
                assert src.joint.alphabet.spelling.render(text.encode()).strip_labels() == prompt
                digest = h(text)
                stats["questions"] += 1
                stats["prior"] += int(digest == orig["question"])
                stats["training"] += int(digest in seen or digest in more)
                stats["duplicate"] += int(digest in unique)
                stats["longest"] = max(
                    stats["longest"], len(prompt) + max(p["n"] for p in record["pages"].values()) + 2
                )
                unique.add(digest)
                yield dict(
                    number=j * 4 + t,
                    split=record["split"],
                    ordinal=record["ordinal"],
                    text=digest,
                    old=orig["question"],
                    ink=prompt.fingerprint,
                    wire=forms.pack(src.joint, prompt),
                )


def requests(src, pin):
    fixed = check.read(OUT, pin)
    prompts = load_rows(X, fixed["files"][X.name])
    for j, family in enumerate(a.new.requests(a.FRESH)):
        pages = {k: a.unpack(src.joint, p["wire"], p["page"]) for k, p in family["pages"].items()}
        for t, row in enumerate(family["questions"]):
            r = next(prompts)
            assert (
                r["number"] == j * 4 + t
                and r["old"] == row["question"]
                and r["ordinal"] == family["ordinal"]
            )
            q = a.unpack(src.joint, r["wire"], r["ink"])
            for layout in a.new.SHEETS:
                yield a.create(src, "new", r["number"], layout, q, pages[layout])
    assert j == 127 and next(prompts, None) is None


def verify(pin):
    row = check.read(OUT, pin)
    assert row["bindings"] == binding()
    for path in (X, Y):
        check.check(path, row["files"][path.name])
    assert row["questions"]["questions"] == 512 and row["training"]["examples"] == m.DRAWS
    return row


def prepare():
    root = bounds(8, False)
    start = perf_counter()
    if any(k.exists() for k in (X, Y, OUT)):
        raise FileExistsError("Retain the initial roster")
    HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = binding()
    stats = Counter()
    src = a.plan.Sources()
    roster = save_rows(X, generate(src, stats))
    assert stats["questions"] == 512 and stats["longest"] <= 4096
    assert len(list(load_rows(X, roster))) == stats["questions"]
    print("input", dict(stats), flush=True)
    labels = d.verify(fit.TRAIN)
    assert labels == read(d.OUT / "training.json")
    examples = m.Course()
    bank = np.memmap(examples.root / "source.bin", dtype="<i4", mode="r")
    cells = labels["pictures"]
    assert cells["printed"] == 23814 and cells["distinct_48px"] == 55829
    arrays, detail = forecast(examples.records, examples.events, bank, cells["printed"])
    np.savez_compressed(Y, **arrays)
    files = {X.name: roster, Y.name: sha(Y)}
    result = dict(
        bindings=lock, files=files, questions=dict(stats), training=detail, cost=receipt(root, start)
    )
    check.save(OUT, result)
    print(sha(OUT))


if __name__ == "__main__":
    prepare(*sys.argv[1:])
