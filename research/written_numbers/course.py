"""Construct matched number and equation courses from publisher annotations.

Only a question's digest is needed to keep evaluation problems out. The
course builder never opens an evaluation answer or evaluates an expression.
"""

from collections import Counter
from functools import lru_cache
import re
import sys
import numpy as np

from equisymbol.answer_runs.tape import BANK, SOURCE, BARRIER
from equisymbol.written_numbers.forms import MODES, Form, MAX_MARKS
from equisymbol.letter_parts.marks import palette
from equisymbol.ink_translation.addresses import pixels
from research.answer_runs import course as previous
from research.phrase_ink import learn
from . import panel, sources, study as s
from .study import c

EPOCHS = 3
CAP = 2048
ROSTER = "lessons.gz"
ORDER = "order.i32"
PLAN = "shape.i32"
CODE = [
    s.R / "course.py",
    *panel.CODE,
    *learn.BINDINGS,
    previous.s.R / "course.py",
    "equisymbol/phrase_ink/model.py",
    "equisymbol/following_ink/model.py",
]


def targets(solution):
    answer = sources.number(solution)
    parts = re.findall(r"<<([^<>]+)>>", solution)
    if (
        not parts
        or len(parts) != solution.count("<<")
        or len(parts) != solution.count(">>")
    ):
        return None
    if any(not re.fullmatch(r"[0-9.+*/()\-]+=[0-9.+*/()\-]+", z) for z in parts):
        return None
    return dict(number=answer, work="; ".join(parts) + " | " + answer)


def addresses(tape):
    # Materialize each physical letter once. Reading these exact pixels must
    # agree with reading a complete typed field through the production port.
    @lru_cache(maxsize=4096)
    def address(k):
        bank = palette()
        if k == " ":
            tile = bank.glyphs[" "]
        else:
            tile = bank.typed(k).reading.cells[0]
        return tape.ink.inverse.get(pixels(tile), BARRIER)

    return lambda text: tuple(map(address, text))


def sequences(tape, cases, excluded):
    counters = Counter()
    seen = set()
    modes = {k: Form(tape, k) for k in MODES}
    glyphs = addresses(tape)
    ledger = []
    seq = {k: [] for k in MODES}
    arrays = {k: [] for k in MODES}
    totals = {k: Counter() for k in MODES}
    for i, q, raw in cases:
        counters["published"] += 1
        source = sources.identifier(q)
        if source in excluded:
            counters["collision"] += 1
            continue
        y = targets(raw)
        if not y:
            counters["annotation"] += 1
            continue
        if max(map(len, y.values())) >= MAX_MARKS:
            counters["answer_width"] += 1
            continue
        out = {k: glyphs(y[k]) for k in MODES}
        if any(BARRIER in v for v in out.values()):
            counters["target_mark"] += 1
            continue
        source_marks = glyphs(q)
        lines = {k: fo.plan(source_marks) for k, fo in modes.items()}
        if not all(v.within for v in lines.values()):
            counters["source_width"] += 1
            continue
        key = (i + 1) * 1024 + 1
        slot = len(ledger)
        counters["duplicate"] += int(source in seen)
        seen.add(source)
        counters["ineligible_marks"] += source_marks.count(BARRIER)
        counters["questions_unknown"] += int(BARRIER in source_marks)
        counters["prompts"] += len(q)
        counters["equations"] += raw.count("<<")
        row = dict(
            index=i,
            position=slot,
            source=c.digest(q),
            identity=source,
            marks=len(source_marks),
            unknown=source_marks.count(BARRIER),
            equations=raw.count("<<"),
            targets={},
        )
        if slot % 64 == 0:
            assert tape.observed(palette().typed(q).eqr) == source_marks
            counters["question_checks"] += 1
        for k in MODES:
            gold = tape.compress(out[k])
            prompt = lines[k].line
            assert tuple(a for z in gold for a in tape.abc.paths[z]) == out[k]
            assert 0 < len(gold) <= len(out[k])
            if slot % 64 == 0:
                packet = tape.ink.packet(out[k])
                assert tape.ink.display(packet) == y[k]
                assert tape.abc.recover(
                    tape.ink, packet, [len(tape.abc.paths[z]) for z in gold]
                ) == list(gold)
                counters["target_checks"] += 1
            x = [
                key,
                len(arrays[k]),
                len(prompt),
                len(gold) + 1,
                len(out[k]),
                MODES.index(k),
            ]
            seq[k].append(x)
            arrays[k].extend(prompt + gold + (0,))
            totals[k].update(
                input=len(prompt),
                target=len(gold) + 1,
                marks=len(out[k]),
                positions=len(prompt) + len(gold),
            )
            row["targets"][k] = dict(
                text=c.digest(y[k]), length=len(out[k]), runs=len(gold)
            )
        ledger.append(row)
        if len(ledger) % 1000 == 0:
            print("examples", len(ledger), flush=True)
    counters["retained"] = len(ledger)
    assert (
        len(ledger)
        + sum(
            counters[k]
            for k in (
                "collision",
                "annotation",
                "target_mark",
                "answer_width",
                "source_width",
            )
        )
        == counters["published"]
    )
    return (
        {
            k: (np.asarray(seq[k], dtype="<i4"), np.asarray(arrays[k], dtype="<i4"))
            for k in MODES
        },
        ledger,
        counters,
        totals,
    )


def schedule(index, cap=CAP, epochs=EPOCHS):
    """Common physical padding and exactly matched examples at every step."""
    n = len(index[MODES[0]])
    if not n or not all(
        np.array_equal(index[k][:, 0], index[MODES[0]][:, 0]) for k in MODES
    ):
        raise ValueError("The two assignments disagree")
    occupied = np.maximum.reduce([ix[:, 2] + ix[:, 3] - 1 for ix in index.values()])
    widths = (occupied + 7) // 8 * 8
    if max(widths) > cap:
        raise ValueError("Over-wide trajectory")
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    actions = []
    batches = []
    for epoch in range(epochs):
        groups = []
        for w in np.unique(widths):
            examples = np.flatnonzero(widths == w)
            rng.shuffle(examples)
            batch = cap // int(w)
            for j in range(0, len(examples), batch):
                take = examples[j : j + batch]
                quota = max(int(ix[take, 3].max()) for ix in index.values())
                length = max(int(ix[take, 4].max()) for ix in index.values())
                groups.append((take, (len(take), int(w), quota, length)))
        rng.shuffle(groups)
        order = np.concatenate([x for x, v in groups])
        assert np.array_equal(np.sort(order), np.arange(n))
        actions.extend(order)
        batches.extend(v for x, v in groups)
    plan = np.asarray(batches, dtype="<i4")
    assert int(plan[:, 0].sum()) == len(actions) == epochs * n
    assert np.all(plan[:, 0] * plan[:, 1] <= cap)
    return np.asarray(actions, dtype="<i4"), plan


def open_data(doc):
    data = {}
    for k in MODES:
        ix = np.fromfile(s.file(doc, k + ".index.i32"), dtype="<i4").reshape(-1, 6)
        store = np.fromfile(s.file(doc, k + ".runs.i32"), dtype="<i4")
        assert len(ix) == doc["counts"]["retained"] and np.all(np.diff(ix[:, 0]) > 0)
        assert np.all(ix[:, 0] % 1024 == 1) and np.all(ix[:, 5] == MODES.index(k))
        assert np.array_equal(
            np.r_[ix[:, 1], len(store)], np.r_[0, np.cumsum(ix[:, 2] + ix[:, 3])]
        )
        assert np.all(store[ix[:, 1] + ix[:, 2] + ix[:, 3] - 1] == 0)
        assert int(ix[:, 3].sum()) == doc["totals"][k]["target"]
        data[k] = ix, store
    order, plan = schedule({k: v[0] for k, v in data.items()})
    assert s.file(doc, ORDER).read_bytes() == order.tobytes()
    assert s.file(doc, PLAN).read_bytes() == plan.tobytes()
    assert len(plan) == doc["updates"]
    return data, order, plan


def main(pin):
    t, b = s.begin(
        "course",
        *CODE,
        c.check(s.path("observe"), pin),
        c.check(sources.TRAIN, sources.PINS[sources.TRAIN]),
    )
    camera = s.read("observe", pin)
    questions = s.read("panel", camera["panel"])
    avoid = set(s.rows(questions, panel.EXCLUDE))
    assert len(avoid) == questions["links"]
    tape = previous.tapes()
    data, ledger, counts, totals = sequences(tape, sources.classroom(), avoid)
    assert counts["published"] == 7473 and counts["retained"] >= 7000
    order, plan = schedule({k: v[0] for k, v in data.items()})
    arrays = {ORDER: order, PLAN: plan}
    for k, (ix, store) in data.items():
        arrays[k + ".index.i32"] = ix
        arrays[k + ".runs.i32"] = store
    files = {
        key: c.install(s.W / key, lambda f: f.write(v.tobytes()))
        for key, v in arrays.items()
    }
    files[ROSTER] = c.rows(s.W / ROSTER, ledger)
    print("aligned", counts, totals, len(plan), flush=True)
    record = dict(
        files=files,
        observe=pin,
        panel=camera["panel"],
        bank=BANK,
        source=SOURCE,
        counts=counts,
        totals=totals,
        cap=CAP,
        passes=EPOCHS,
        updates=len(plan),
        questions=len(order),
        padded=int(plan[:, 0] @ plan[:, 1]),
        longest=int(plan[:, 1].max()),
        seed=s.SEED,
    )
    open_data(record)
    s.finish("course", t, b, **record)


if __name__ == "__main__":
    main(*sys.argv[1:])
