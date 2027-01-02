"""Exact normalized source-field collision screen on the runs used by the model.

No comparison of held labels. Screen whole fields including short prompts, with
the questions and passages of the reading course counted separately.
"""

from collections import Counter, defaultdict
import unicodedata
import numpy as np
import sys
from . import study as s, training, emit
from .emit import a, t, d
from .study import c

CODE = [*emit.CODE, s.R / "screen.py"]


def key(text):
    label = "".join(
        x for x in unicodedata.normalize("NFKC", text).casefold() if x.isalnum()
    )
    return c.digest(label) if label else None


def decode(tape, packet):
    return "".join(tape.ink.names[x] if x >= 2 else "?" for x in packet)


def content(line, start, end):
    if not end or line[: len(start)] != start or line[-len(end) :] != end:
        raise ValueError("Course boundary differs")
    return line[len(start) : -len(end)]


def split_fields(tape, task, ids, reverse, prefix):
    abc = tape.abc
    runs = content(ids, prefix, abc.suffix)
    if task == emit.T:
        return [("translate", b"".join(reverse[k] for k in runs).decode("ascii"))]

    def text(z):
        return decode(tape, (c for k in z for c in abc.paths[k]))

    if task == emit.A:
        i = runs.index(tape.boundary[0])
        assert runs[i : i + len(tape.boundary)] == tape.boundary
        return [
            ("page", text(runs[:i])),
            ("question", text(runs[i + len(tape.boundary) :])),
        ]
    return [("calculate", text(runs))]


def index(tape, data):
    abc = tape.abc
    reverse = dict(zip(abc.lookup, abc.spell, strict=True))
    assert all(reverse[k] == v for k, v in zip(abc.lookup, abc.spell, strict=True))
    prefixes = (tape.prefix, abc.prefix, *[d.Form(tape, k).prefix for k in d.MODES])
    fields = defaultdict(set)
    summary = Counter()
    numeric = []
    for k, prefix in zip(training.TASKS, prefixes, strict=True):
        ix, raw, order, _ = data[k]
        number = []
        for position in np.unique(order):
            _, offset, count, *_ = ix[position].tolist()
            values = split_fields(
                tape, k, tuple(raw[offset : offset + count].tolist()), reverse, prefix
            )
            for name, label in values:
                tag = key(label)
                if k in d.MODES:
                    number.append(tag)
                    if k == d.MODES[-1]:
                        continue
                summary[name] += 1
                if tag:
                    fields[name].add(tag)
        if number:
            numeric.append(number)
    assert numeric[0] == numeric[1]
    assert dict(summary) == dict(
        page=56748, question=56748, translate=24576, calculate=7372
    )
    return fields, summary


def requests(tape):
    camera = a.s.read("camera", emit.CAMERA)
    for meta, q, _ in a.units(camera, tape):
        for field in ("page", "question"):
            yield field, meta["index"], decode(tape, getattr(q, field)) if q else ""
    reader, _, keys, address = t.questions()
    for j, r in enumerate(address):
        loc = r["location"]
        yield (
            "translate_" + r["view"],
            j,
            reader.table.unpack(keys[loc]).decode("ascii") if loc is not None else "",
        )
    for j, (meta, batch) in enumerate(d.entries(emit.number_sources(), tape)):
        yield (
            "calculate_" + meta["view"],
            j,
            decode(tape, batch["number"].marks) if batch else "",
        )


def main():
    clock, b = s.begin(
        "screen",
        *CODE,
        c.check(a.s.path("camera"), emit.CAMERA),
        d.s.path("observe"),
        t.s.old.path("camera"),
        t.s.old.path("outputs"),
        *[c.check(x.path("preflight"), training.PINS[x.NAME]) for x in (a.s, t.s, d.s)],
    )
    _, data, _, exposure, _ = training.cohorts()
    tape = a.course.tapes()
    fields, stats = index(tape, data)
    held = defaultdict(Counter)
    collisions = []
    for name, i, text in requests(tape):
        u = key(text)
        h = held[name]
        h["requests"] += 1
        if not u:
            h["unavailable"] += 1
            continue
        for label, known in fields.items():
            if u in known:
                h[label] += 1
                collisions.append(
                    dict(view=name, position=i, in_course=label, identity=u)
                )
    assert (
        held["question"]["requests"] == 1910
        and held["calculate_picture"]["requests"] == 900
    )
    print(stats, dict(held), flush=True)
    s.finish(
        "screen",
        clock,
        b,
        exposure=exposure,
        total=stats,
        distinct={k: len(v) for k, v in fields.items()},
        held=held,
        matches=len(collisions),
        files={"collisions.gz": c.rows(s.W / "collisions.gz", collisions)},
    )


if __name__ == "__main__":
    assert len(sys.argv) == 1
    main()
