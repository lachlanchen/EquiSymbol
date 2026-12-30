"""Parity with live and saved ordinary histories, and a clock on the application."""

from collections import Counter
from math import ceil
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import orjson
import torch

from equisymbol.document_eye import conversation, replay, runtime, session
from equisymbol.visual_dialogue import reading_notebook
from research.reading_conversation import emit, study as t, notes
from research.reading_conversation.study import c, z

PATH = c.BASE / "conversation-replay"
ROOT = Path("research/conversation_replay")
RULE = "616d0c4c325651fc3bb2c82159603b5041b8bd7f499a4f3d2bda063bcb31ab23"
STAGE = "trial"
FILES = [
    ROOT / "__init__.py",
    ROOT / "trial.py",
    t.R / "notes.py",
    t.R / "emit.py",
    t.S / "replay.py",
    Path("research/formal/NotebookReplay.lean"),
    PATH / "kernel.json",
    PATH / "storage.md",
    *[
        Path("equisymbol/visual_dialogue") / (k + ".py")
        for k in (
            "shared_writing",
            "continuous",
            "flow",
            "surface",
            "network",
            "session",
        )
    ],
]
SEED = 512296


def signature(record):
    """Include every mark, handle and approach to stopping, omit only the clocks."""
    return orjson.dumps(
        {k: v for k, v in record.items() if k not in ("timing", "seconds")},
        option=orjson.OPT_SORT_KEYS,
    )


def compare(item, expected, files):
    if item is None or expected is None:
        same = item is expected
        return dict(exact=same, present=item is not None, expected=expected is not None)
    a, b = signature(item.record), signature(expected)
    same = a == b and item.files == files
    n = conversation.replay(item.record, {k: item.files[k] for k in conversation.CORE})
    return dict(
        exact=same,
        present=True,
        expected=True,
        decisions=n,
        ready=item.record["ready"],
        terminal=item.record["answer"]["stop"],
        positions=item.record["positions"],
        reused=item.record["reused"],
        sha256=c.digest(a),
        prior=c.digest(b),
    )


def sequence(article):
    if article["index"] >= 4:
        return "B"
    return "BAAB" if article["ordinal"] % 2 else "ABBA"


def issue(talk, page, questions):
    values = []
    for j, q in enumerate(questions):
        if j and not talk.ready:
            values.append(None)
            continue
        try:
            out = talk.ask(
                q, page=None if j else page, follow=bool(j), limit=64, show_inputs=False
            )
        except ValueError as problem:
            if "conversation is full" not in str(problem):
                raise
            talk.reset()
            out = None
        values.append(out)
    return values


def clock(talk, name, source, queries):
    talk.reset()
    torch.cuda.synchronize()
    energy = z.s.energy()
    start = perf_counter()
    values = issue(talk, source, queries)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    meter = z.s.measure(energy)
    return values, dict(
        method=name, seconds=elapsed, joules=meter["joules"], boundary=meter["boundary"]
    )


def snapshot(book):
    """Take a private CPU copy with every bit retained, including signed zero."""
    state = book.history
    if state is None:
        return book.storage(), None, ()
    return (
        book.storage(),
        state.content.ids,
        tuple(
            x.detach().to("cpu", copy=True).contiguous()
            for x in reading_notebook.tensors(state)
        ),
    )


def same_branch(saved, live):
    memory, ids, tensors = saved
    assert memory == live.storage()
    state = live.history
    if state is None:
        assert ids is None and not tensors
        return 0
    assert ids == state.content.ids
    # Poison the disposable area *after* committing the branch. A stale
    # reference into any scratch row must be visible in the comparison.
    live.workspace.slots.fill_(float("nan"))
    for x, y in zip(tensors, reading_notebook.tensors(state), strict=True):
        assert x.shape == y.shape and x.dtype == y.dtype
        assert torch.equal(
            x.view(torch.uint8), y.detach().cpu().contiguous().view(torch.uint8)
        )
    return state.n


@torch.inference_mode()
def check_history(a, b, src, queries):
    a.reset()
    b.reset()
    b.notebook.workspace.slots.fill_(float("nan"))
    sizes = []
    ordinary = []
    for talk in (a, b):
        for j, q in enumerate(queries):
            if j and not talk.ready:
                if talk is b:
                    assert len(ordinary) == j
                break
            try:
                card = talk.ask(
                    q,
                    page=None if j else src,
                    follow=bool(j),
                    limit=64,
                    show_inputs=False,
                )
            except ValueError as e:
                if "conversation is full" not in str(e):
                    raise
                if talk is a:
                    ordinary.append(str(e))
                else:
                    assert len(ordinary) == j + 1 and ordinary[j] == str(e)
                break
            if talk is a:
                ordinary.append((card, snapshot(a.notebook)))
            else:
                one, saved = ordinary[j]
                assert compare(card, one.record, one.files)["exact"]
                sizes.append(same_branch(saved, b.notebook))
        talk.reset()
    assert len(sizes) == sum(not isinstance(v, str) for v in ordinary)
    return sizes


@torch.inference_mode()
def cancel(talk, src, q):
    talk.reset()
    try:
        talk.ask(q, follow=True)
    except ValueError as e:
        assert "follow-up" in str(e)
    else:
        raise AssertionError("Accepted a stale continuation")
    talk.ask(q, page=src, limit=64)
    old = talk.notebook.history

    def stop(i, glyph):
        raise InterruptedError

    obj = talk.net.writer.see(session.one(q)).read()
    try:
        with talk.gate.turn(), talk.notebook.tentative():
            talk.notebook.ask(obj, sight=True, limit=64, before_feedback=stop)
    except InterruptedError:
        assert old is talk.notebook.history and not talk.notebook.workspace.n
    else:
        raise AssertionError("Expected cancellation")
    talk.reset()
    return True


def note_pair(a, b, lang, ex):
    src, q, _ = notes.content(lang, ex)
    a.reset()
    b.reset()
    first = a.ask(q, page=src)
    a.reset()
    second = b.ask(q, page=src)
    typed = compare(second, first.record, first.files)
    a.reset()
    b.reset()
    pg = first.files["page.eqg"]
    qs = first.files["question.eqg"]
    incoming = a.ask(qs, page=pg)
    a.reset()
    again = b.ask(qs, page=pg)
    anonymous = compare(again, incoming.record, incoming.files)
    a.reset()
    b.reset()
    return dict(
        lang=lang,
        edited=ex,
        typed=typed,
        anonymous=anonymous,
        same_pixels=all(first.files[k] == incoming.files[k] for k in conversation.CORE),
    )


def ordered_clocks(rows):
    selected = []
    for line in rows:
        passes = line["passes"]
        if len(passes) == 1:
            assert line["index"] >= 4 and passes[0]["method"] == "B"
            continue
        assert len(passes) == 4 and "".join(x["method"] for x in passes) == sequence(
            line
        )
        selected.append(line)
    chosen = sorted(selected, key=lambda d: (d["domain"], d["index"]))
    assert sorted(Counter(x["domain"] for x in chosen).values()) == [4] * 5
    return chosen


def times(rows, compilation):
    subset = ordered_clocks(rows)
    clocks = np.array(
        [
            [
                sum(p["seconds"] for p in r["passes"] if p["method"] == m) / 2
                for m in "AB"
            ]
            for r in subset
        ],
        float,
    )
    assert np.isfinite(clocks).all() and (clocks > 0).all()
    bill = [p["joules"] for r in subset for p in r["passes"]]
    energy = None
    if all(isinstance(x, (int, float)) and x >= 0 for x in bill):
        energy = [
            sum(p["joules"] for r in subset for p in r["passes"] if p["method"] == m)
            / 2
            for m in "AB"
        ]
    diff = clocks[:, 0] - clocks[:, 1]
    gen = np.random.Generator(np.random.PCG64(SEED))
    ids = gen.integers(0, 4, (10000, 5, 4)) + 4 * np.arange(5)[None, :, None]
    ci = np.quantile(diff[ids].mean((1, 2)), [0.025, 0.975]).tolist()
    a, b = clocks.sum(0)
    return dict(
        stories=len(subset),
        methods=["ordinary", "replay"],
        seconds=clocks.sum(0).tolist(),
        joules=energy,
        wins=int((diff > 0).sum()),
        seconds_saved_per_story=float(diff.mean()),
        ci=ci,
        ratio=float(a / b),
        break_even_stories=ceil(compilation / diff.mean()) if a > b else None,
        decisions=sum(
            t.get("decisions", 0) for r in subset for t in r["passes"][0]["turns"]
        ),
    )


def obtain(pin):
    check = t.read("check", pin)
    previous = t.read("result", check["result"])
    seal = t.read("seal", previous["seal"])
    release = t.read("responses", seal["responses"])
    assert check["stories"] == 100
    return release


def plate(bank, story, other, release):
    pages, items = emit.task(bank, story, other)
    example = pages["intact"][0]
    qs = [x[0] for x in items]
    answers = []
    with ZipFile(t.file(release, t.name(story["ordinal"]))) as old:
        opts = emit.record(old, story, other, release["bindings"])
        for j in range(4):
            key = f"intact/{j}"
            prev = opts["results"][key]
            files = (
                {}
                if prev is None
                else {k: old.read(f"{key}/{k}") for k in conversation.CORE}
            )
            answers.append((prev, files))
    return example, qs, answers


def main(pin):
    dest = PATH / "trial.json"
    assert not dest.exists()
    tick, bindings = t.begin(
        "conversation-replay-trial",
        *FILES,
        *emit.FILES,
        c.check(PATH / "protocol.md", RULE),
        t.path("check"),
        t.path("result"),
        t.path("seal"),
        t.path("responses"),
        gpu=True,
    )
    prior = obtain(pin)
    spec = z.read("package", prior["package"])
    stories, archive, other = t.panel()
    assert not torch.cuda.is_initialized()
    before = z.s.energy()
    start = perf_counter()
    results = []
    keys = []
    samples = []
    with session.open_reader(
        writer=True, pin=spec["files"][runtime.NAME]
    ) as net, ZipFile(archive) as bank:
        a = conversation.Conversation(net)
        torch.cuda.synchronize()
        loaded = perf_counter()
        baseline = torch.cuda.memory_allocated()
        b = replay.Conversation(net)
        torch.cuda.synchronize()
        ready = perf_counter()
        added = torch.cuda.memory_allocated() - baseline
        w = b.notebook.workspace
        assert len(w.programs) == 52 and w.n == 0
        for i, story in enumerate(stories):
            src, qs, answers = plate(bank, story, stories[other[i]], prior)
            if not i:
                cancelled = cancel(b, src, qs[0])
                for talk in (a, b):
                    talk.reset()
                    issue(talk, src, qs)
                    talk.reset()
            if not story["index"]:
                sizes = check_history(a, b, src, qs)
                keys.append(dict(domain=story["domain"], history=sizes))
            passes = []
            for method in sequence(story):
                talk = a if method == "A" else b
                live, report = clock(talk, method, src, qs)
                report["turns"] = [
                    compare(v, *ref) for v, ref in zip(live, answers, strict=True)
                ]
                passes.append(report)
                talk.reset()
            results.append(
                dict(
                    ordinal=i,
                    index=story["index"],
                    domain=story["domain"],
                    passes=passes,
                )
            )
            if not i or (i + 1) % 5 == 0:
                print(
                    "replay",
                    i + 1,
                    round(perf_counter() - ready, 1),
                    sum(
                        all(v["exact"] for v in p["turns"])
                        for line in results
                        for p in line["passes"]
                    ),
                    flush=True,
                )
        for lang in ("en", "zh"):
            for edit in (False, True):
                samples.append(note_pair(a, b, lang, edit))
        meter = z.s.measure(before)

    compile_s = ready - loaded
    timed = times(results, compile_s)
    turns = [v for line in results for p in line["passes"] for v in p["turns"]]
    first = [
        v
        for r in results
        for p in [next(j for j in r["passes"] if j["method"] == "B")]
        for v in p["turns"]
    ]
    probes = [v[k] for v in samples for k in ("typed", "anonymous")]
    exact = all(x["exact"] for x in turns + probes)
    assert (
        len(first) == 400 and len(turns) == 640 and len(probes) == 8 and len(keys) == 5
    )
    c.verify(bindings)
    receipt = dict(
        stage=STAGE,
        bindings=bindings,
        check=pin,
        method="shared_writing",
        timer=timed,
        extra_bytes=added,
        resident=baseline,
        graphs=len(w.programs),
        scratch=w.slots.nbytes,
        restore_s=loaded - start,
        compile_s=compile_s,
        elapsed_s=perf_counter() - start,
        gpu=meter,
        cost=c.cost(tick),
        histories=keys,
        cancelled=cancelled,
        stories=results,
        notes=samples,
        turns=len(turns),
        notes_checked=len(probes),
        exact=exact,
        display_matches=sum(x["exact"] and x["present"] for x in first),
        missing=sum(not x["present"] for x in first),
        available=bool(exact and timed["ci"][0] > 0),
    )
    print(STAGE, c.save(dest, receipt), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
