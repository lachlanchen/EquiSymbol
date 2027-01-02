"""Teach short replies only on questions outside the entire source release."""

from collections import Counter
import sys
import numpy as np

from equisymbol.answer_runs.tape import BANK, SOURCE, BARRIER
from equisymbol.direct_questions.forms import MODES, Form, tidy
from equisymbol.letter_parts.marks import palette
from research.written_numbers.sources import identifier
from research.written_numbers.course import addresses
from research.reading_transfer import archives, sources
from research.answer_runs import course as previous
from research.phrase_ink import learn
from . import panel, study as s
from .study import c

EPOCHS = 2
CAP = 2048
MAXIMUM = 8192
ROSTER = "lessons.gz"
ORDER = "order.i32"
PLAN = "shape.i32"
FILES = {
    "NaturalQuestionsShort": (
        archives.path("NaturalQuestionsShort"),
        archives.FILES["NaturalQuestionsShort"][1],
    ),
    "DuReader": (
        sources.dv.RAW / "dureader-train.json",
        "137e65191e2f0895d0b3ae8a2af2387b2aa2342642476a616287e150740016ce",
    ),
}
CODE = [
    s.R / "course.py",
    *panel.CODE,
    *learn.BINDINGS,
    previous.s.R / "course.py",
    "research/written_numbers/course.py",
    "research/reading_transfer/archives.py",
    "research/reading_transfer/sources.py",
    "research/enroll_stream_votes.py",
    "equisymbol/phrase_ink/model.py",
    "equisymbol/following_ink/model.py",
]


def candidates(corpus, lines, ids, exclude, counters):
    for i, (uid, context, question, options) in enumerate(lines):
        counters["published"] += 1
        uid = str(uid)
        question = tidy(question)
        folded = identifier(question)
        id_match = uid in ids
        source_match = folded in exclude
        if id_match or source_match:
            counters.update(
                matched=1, matched_id=int(id_match), matched_variant=int(source_match)
            )
            continue
        if not 1 <= len(question) <= 192 or folded == identifier(""):
            counters["question"] += 1
            continue
        answers = []
        for text, start, stop in options:
            if not 0 <= start < stop <= len(context) or text != context[start:stop]:
                counters["incorrect_span"] += 1
                continue
            a = tidy(text)
            if a and len(a) <= 64 and a not in answers:
                answers.append(a)
        if not answers:
            counters["no_short_span"] += 1
            continue
        key = c.digest("\0".join((corpus, uid, folded)))
        yield (key, i, folded, question, answers, uid)


def assemble(tape, records):
    seen = set()
    form = Form(tape)
    glyphs = addresses(tape)
    counts = {}
    totals = Counter()
    seq, values, ledger = [], [], []
    for corpus, lines, counters in records:
        rows = sorted(lines)
        count = 0
        for rank, i, key, q, answers, uid in rows:
            if key in seen:
                counters["duplicate"] += 1
                continue
            if count >= MAXIMUM:
                counters["cap"] += 1
                continue
            for reply in answers:
                out = glyphs(reply)
                if (
                    BARRIER not in out
                    and tape.ink.display(tape.ink.packet(out)) == reply
                ):
                    break
            else:
                counters["unwritable"] += 1
                continue
            marks = glyphs(q)
            plan = form.plan(marks)
            if not plan.within:
                counters["long"] += 1
                continue
            gold = tape.compress(out)
            assert 0 < len(gold) <= len(out) <= 64
            assert tuple(t for j in gold for t in tape.abc.paths[j]) == out
            slot = len(seq)
            if slot % 64 == 0:
                assert tape.observed(palette().typed(q).eqr) == marks
                assert tape.abc.recover(
                    tape.ink,
                    tape.ink.packet(out),
                    [len(tape.abc.paths[j]) for j in gold],
                ) == list(gold)
                counters["reopened"] += 1
            seq.append(
                [
                    (slot + 1) * 1024 + 1,
                    len(values),
                    len(plan.line),
                    len(gold) + 1,
                    len(out),
                    0,
                ]
            )
            values.extend(plan.line + gold + (0,))
            ledger.append(
                dict(
                    corpus=corpus,
                    index=i,
                    uid=uid,
                    rank=rank,
                    identity=key,
                    source=c.digest(q),
                    target=c.digest(reply),
                    slot=slot,
                    marks=len(out),
                    question=len(q),
                    unknown=plan.unknown,
                )
            )
            totals.update(
                input=len(plan.line),
                target=len(gold) + 1,
                marks=len(out),
                positions=len(plan.line) + len(gold),
            )
            seen.add(key)
            counters.update(
                retained=1,
                question_marks=len(q),
                blocked=plan.unknown,
                interrupted=int(plan.unknown > 0),
                answer_marks=len(out),
            )
            count += 1
        assert 2048 <= count <= MAXIMUM and count == counters["retained"]
        assert (
            sum(
                counters[k]
                for k in (
                    "matched",
                    "question",
                    "no_short_span",
                    "duplicate",
                    "cap",
                    "unwritable",
                    "long",
                    "retained",
                )
            )
            == counters["published"]
        )
        counts[corpus] = counters
        print(corpus, counters, flush=True)
    assert len(seen) == len(seq) == len(ledger)
    return (
        np.asarray(seq, dtype="<i4"),
        np.asarray(values, dtype="<i4"),
        ledger,
        counts,
        totals,
    )


def schedule(index, cap=CAP, epochs=EPOCHS):
    """Batch short answers by their padded sequence lengths."""
    n = len(index[MODES[0]])
    if not n or tuple(index) != MODES:
        raise ValueError("Expected one set of training examples")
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
        assert len(ix) == doc["retained"] and np.all(np.diff(ix[:, 0]) > 0)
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
    t, b = s.begin("course", *CODE, c.check(s.path("observe"), pin))
    camera = s.read("observe", pin)
    doc = s.read("panel", camera["panel"])
    (exclude,) = list(s.rows(doc, panel.EXCLUDE))
    ids = set(exclude["ids"])
    blocked = set(exclude["sources"])
    assert (
        len(ids) == doc["cohort"]["ids"] and len(blocked) == doc["cohort"]["excluded"]
    )

    def records():
        for corpus, (f, digest) in FILES.items():
            c.check(f, digest)
            count = Counter()
            yield (
                corpus,
                candidates(corpus, sources.extra(corpus), ids, blocked, count),
                count,
            )
            c.check(f, digest)

    ix, runs, ledger, counts, totals = assemble(previous.tapes(), records())
    assert all(r["identity"] not in blocked and r["uid"] not in ids for r in ledger)
    order, plan = schedule({"ask": ix})
    arrays = {ORDER: order, PLAN: plan, "ask.index.i32": ix, "ask.runs.i32": runs}
    files = {
        k: c.install(s.W / k, lambda f: f.write(v.tobytes())) for k, v in arrays.items()
    }
    files[ROSTER] = c.rows(s.W / ROSTER, ledger)
    record = dict(
        files=files,
        panel=camera["panel"],
        observe=pin,
        bank=BANK,
        source=SOURCE,
        archives={k: d for k, (_, d) in FILES.items()},
        counts=counts,
        totals={"ask": totals},
        retained=len(ledger),
        overlap=0,
        seed=s.SEED,
        cap=CAP,
        passes=EPOCHS,
        updates=len(plan),
        examples=len(order),
        padded=int(plan[:, 0] @ plan[:, 1]),
        longest=int(plan[:, 1].max()),
    )
    open_data(record)
    print("schedule", record["examples"], len(plan), record["padded"], flush=True)
    s.finish("course", t, b, **record)


if __name__ == "__main__":
    main(*sys.argv[1:])
