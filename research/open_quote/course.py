"""Hide training mark identities only after exact reconstruction of the prior bilingual course."""

from collections import Counter
from hashlib import sha256
import sys
import numpy as np

from equisymbol.open_quote.pages import CAP, Book, Pattern, split
from equisymbol.answer_runs.tape import CONTEXT, MAX_MARKS
from research.answer_runs import study as old, course
from . import study as s
from .study import c

METHOD = "c1ed7b851b0a5701a3d632c3e59c872563e88e8da5b612c42d5d6a22965631e9"
SOURCE = "eaece8e022fecebe38912903b911574d81e1bd76442bb510643bc93aac2cb2ee"
FIT = "7a1322bf57b7cf39f51987c1f90e82a40a7a09b135c670b233b70a2b03ee525c"
LIMIT = {
    "english": (2048, 4096),
    "translated": (2048, 4096),
    "cmrc": (0, 2048),
    "paired": (512, 1024),
    "checklist": (256, 256),
}
assert sum(map(sum, LIMIT.values())) == 16384
INDEX = "lessons.i32"
DATA = "runs.i32"
LOG = "visibility.jsonl.gz"
BIND = [
    *course.CODE,
    old.R / "study.py",
    s.R / "course.py",
    "equisymbol/answer_runs/decoder.py",
    "equisymbol/answer_runs/law.py",
    "tests/test_open_quote.py",
    "tests/test_open_course.py",
]


def unpack(tape, row, array, address):
    """Recover only complete originals. No substitution of a hidden input."""
    key, offset, n, q, marks, _ = map(int, row)
    assert key == address["index_address"] and key % 1024 and not address["calibration"]
    line = tuple(map(int, array[offset : offset + n]))
    target = tuple(map(int, array[offset + n : offset + n + q]))
    prefix, suffix, divide = tape.prefix, tape.abc.suffix, tape.boundary
    assert (
        line[: len(prefix)] == prefix
        and line[-len(suffix) :] == suffix
        and target[-1] == 0
        and 0 not in target[:-1]
    )
    inner = line[len(prefix) : -len(suffix)]
    pos = [
        i
        for i, k in enumerate(inner)
        if k == divide[0] and inner[i : i + len(divide)] == divide
    ]
    assert len(pos) == 1
    x = pos[0]
    fields = []
    for ids, k in zip(
        (inner[:x], inner[x + len(divide) :], target[:-1]),
        ("source", "question", "target"),
        strict=True,
    ):
        base = tuple(m for v in ids for m in tape.abc.paths[v])
        if c.digest("".join(tape.ink.names[m] for m in base)) != address[k]:
            return None
        fields.append(base)
    assert fields[0] and fields[1] and len(fields[2]) == marks
    assert bool(marks) == address["positive"]
    return tuple(fields)


def choose(page, question, answer, space, key):
    raw = sha256(f"anonymous-quote-v1/{key}/".encode()).digest()
    budget = 1 << (raw[0] % 8)
    priority = bool(answer) and bool(raw[1] % 2)
    wanted = set(answer) if priority else set()

    def order(k):
        return k not in wanted, sha256(raw + k.to_bytes(4, "little")).digest()

    candidates = sorted((set(page) | set(question)) - {space}, key=order)
    return candidates[:budget], priority, budget


def lesson(book, fields, key):
    base = book.base
    p, q, g = fields
    hide, priority, budget = choose(p, q, g, base.ink.destination[" "], key)
    if not hide:
        return "no_marks", None
    obs = Pattern.allocate(p, q, book.first, hide)
    assert not obs.overflow and len(obs.codes) == len(hide) <= CAP
    target = tuple(obs.codes.get(i, i) for i in g)
    line = book.line(obs.page, obs.question)
    if len(line) + MAX_MARKS > CONTEXT:
        return "long", None
    reply = split(base, target) if target else ()
    if g:
        assert any(
            target == obs.page[i : i + len(g)]
            for i, v in enumerate(obs.page)
            if v == target[0]
        )
        assert tuple(m for v in reply for m in book.abc.paths[v]) == target
    details = dict(
        priority=priority,
        budget=budget,
        hidden=hide,
        active=len(hide),
        source=sum(m >= book.first for m in obs.page),
        question=sum(m >= book.first for m in obs.question),
        reply=sum(m >= book.first for m in target),
    )
    return "kept", (line, reply + (0,), details)


def iter_selected(tape, ix, data, entries, counts):
    book = Book(tape)
    kept = Counter()
    seen = set()
    for i, (row, entry) in enumerate(zip(ix, entries, strict=True)):
        assert i == entry["index"] and entry["calibration"] == bool(row[0] % 1024 == 0)
        if entry["calibration"]:
            continue
        d = entry["domain"]
        k = int(entry["positive"])
        tag = d + ("-answer" if k else "-refuse")
        if kept[tag] >= LIMIT[d][k]:
            continue
        fields = unpack(tape, row, data, entry)
        if fields is None:
            counts["not_original"] += 1
            continue
        ok, payload = lesson(book, fields, int(row[0]))
        if ok != "kept":
            counts[ok] += 1
            continue
        line, target, details = payload
        assert entry["uid"] not in seen
        seen.add(entry["uid"])
        kept[tag] += 1
        counts[tag] += 1
        counts.update(
            lessons=1,
            positive=k,
            marks=len(fields[2]),
            targets=len(target),
            prefix=len(line),
            has_local_answer=int(details["reply"] > 0),
            locals_written=details["reply"],
            preferred=int(details["priority"]),
            seen_in_question=int(details["question"] > 0),
        )
        yield (
            int(row[0]),
            len(fields[2]),
            line,
            target,
            dict(index=i, tag=tag, group=entry["group"], **details),
        )


def compile_data(tape, ix, data, rows):
    entries = []
    values = []
    records = []
    counts = Counter()
    for key, n, p, q, rec in iter_selected(tape, ix, data, rows, counts):
        entries.append((key, len(values), len(p), len(q), n, rec["active"]))
        records.append(rec)
        values.extend(p)
        values.extend(q)
    return (
        np.asarray(entries, dtype="<i4"),
        np.asarray(values, dtype="<i4"),
        records,
        counts,
    )


def read(doc):
    ix = np.fromfile(s.file(doc, INDEX), dtype="<i4").reshape(-1, 6)
    data = np.fromfile(s.file(doc, DATA), dtype="<i4")
    assert ix[:, 2:4].sum() == len(data) and np.all(ix[:, 0] % 1024 > 0)
    assert (ix[:, 2] + ix[:, 3] - 1).max() <= CONTEXT and 1 <= ix[:, 5].min() <= ix[
        :, 5
    ].max() <= CAP
    return ix, data


def main(source, fit):
    if source != SOURCE or fit != FIT:
        raise ValueError("Unknown parent")
    t, b = s.begin(
        "course",
        *BIND,
        c.check(s.A / "training.md", METHOD),
        c.check(old.path("course"), source),
        c.check(old.path("fit"), fit),
    )
    doc = old.read("course", source)
    assert old.read("fit", fit)["course"] == source
    idx = np.fromfile(old.file(doc, course.INDEX), dtype="<i4").reshape(-1, 6)
    runs = np.fromfile(old.file(doc, course.STORE), dtype="<i4")
    assert len(idx) == doc["train"]["lines"] + doc["calibration"]["lines"]
    tape = course.tapes()
    ix, data, ledger, totals = compile_data(
        tape, idx, runs, old.rows(doc, course.ROSTER)
    )
    print(totals, flush=True)
    assert 12288 <= totals["lessons"] == len(ix) <= 16384
    assert (
        int((ix[:, 2] + ix[:, 3]).sum()) == len(data)
        and int(ix[:, 3].sum()) == totals["targets"]
    )
    file = {LOG: c.rows(s.W / LOG, ledger)}
    for k, v in ((INDEX, ix), (DATA, data)):
        file[k] = c.install(s.W / k, lambda f: f.write(v.tobytes()))
    levels = {k: Counter(w[k] for w in ledger) for k in ("budget", "active", "reply")}
    s.finish(
        "course",
        t,
        b,
        files=file,
        totals=totals,
        levels=levels,
        longest=int((ix[:, 2] + ix[:, 3] - 1).max()),
        groups=len({w["group"] for w in ledger}),
        parent=fit,
        original=source,
        choices=tape.abc.count,
        marks=len(tape.ink.names) - 2,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
