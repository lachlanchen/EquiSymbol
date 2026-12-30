"""Fresh review requests, no reviewer annotation or family flag in the reader."""

import sys
from time import perf_counter
from zipfile import ZipFile
from collections import Counter

import torch
from equisymbol import shared_turns as u
from research.turn_memory import emit as prior
from research.shared_turns import emit as old
from research.reading_together import emit as trained
from . import study as s
from .study import c


def replay(arm, pin):
    assert arm in s.ARMS
    common = arm == "joint"
    if common:
        assert pin == s.JOINT
    base = old.s if common else trained.s
    key = "read-" + arm
    manifest = base.read(key, pin)
    assert manifest["arm"] == arm and manifest["cuts"] == old.cuts()
    state = manifest["weights"]
    assert state["joint"] == old.s.PIN and len(state["bank"]) == 8
    return manifest, c.pins([base.path(key)]) | manifest["bindings"]


def restore(arm, doc):
    cfg = doc["weights"]
    if arm == "joint":
        return u.t.Reader.restore(
            arm="joint", state=None, root=old.s.W, device="cuda:0", graphs=True, **cfg
        )
    return u.Reader.restore(
        trained.Transfer(**cfg), root=trained.s.W, device="cuda:0", graphs=True
    )


def task(net, limits, page, q, save):
    if q is None:
        return dict(failure="printer", seconds=0)
    start = perf_counter()
    session, err, _ = prior.opened(net, "live", page)
    if err is not None:
        return dict(
            failure="printer" if err == "printer" else "page",
            seconds=perf_counter() - start,
        )
    step, original, display, _, err = prior.issue(session, q)
    if err is not None:
        return dict(failure="question", seconds=perf_counter() - start)
    reject = old.declined(net, step, limits)
    prior.sync()
    duration = perf_counter() - start
    assert step.turns == 1 and not step.previous
    answer = step.output
    out = dict(
        failure=None,
        n=session.page.n,
        q=step.question,
        photographed=step.observation.photographed,
        length=len(display.ink),
        unknown=len(display.unidentified),
        word=answer.word,
        start=answer.left,
        end=answer.right,
        source_eqg=save(original.payload),
        answer_eqg=save(display.payload),
        text=None if display.unidentified else "".join(display.characters),
        reject=bool(reject),
        seconds=duration,
    )
    if net.mode == "joint":
        value = u.t.ws.m.combine(step.observation.windows, step.question, step.views)
        out.update(log_odds=float(value.log_odds), language=int(value.language))
    return out


def run(net, docs, roster, save, totals, clock):
    rows = list(s.entries(roster, s.SOURCE))
    with ZipFile(s.file(roster, s.PICS)) as z:
        for j, req in enumerate(s.requests(rows), 1):
            m = req["view"]
            if m == "type":
                page = rows[req["source"]]["page"]
                q = rows[req["i"]]["query"]
            else:
                page = s.blob(z, req["page"])
                q = s.blob(z, req["question"])
            result = task(net, docs["cuts"], page, q, save)
            totals[m] += 1
            clock[m] += result["seconds"]
            yield req | result
            if not j % 256:
                print(j, round(sum(clock.values()), 3), flush=True)
    assert list(totals.values()) == [s.TOTAL] * len(s.VIEWS)


def main(arm, src, pin):
    assert arm in s.ARMS
    t, b = s.begin(
        arm,
        s.ROOT / "emit.py",
        s.path("sources"),
        old.s.R / "emit.py",
        trained.s.R / "emit.py",
        trained.s.R / "study.py",
        prior.s.R / "emit.py",
        "equisymbol/shared_turns.py",
        "equisymbol/turn_reader.py",
        gpu=True,
    )
    roster = s.read("sources", src)
    doc, extra = replay(arm, pin)
    assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(0.93, 0)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    board = s.energy.energy()
    start = perf_counter()
    net = restore(arm, doc)
    prior.sync()
    elapsed = perf_counter() - start
    warm = prior.warmup(net)
    print(arm, "loaded", round(elapsed, 3), flush=True)
    tape = arm + ".zip"
    records = arm + ".jsonl.gz"
    totals, clock = Counter(), Counter()
    with ZipFile(s.WORK / tape, "x", allowZip64=True) as z:
        save = prior.Payloads(z)
        log = c.rows(s.WORK / records, run(net, doc, roster, save, totals, clock))
    files = {records: log, tape: c.sha(s.WORK / tape)}
    s.finish(
        arm,
        t,
        b | extra,
        board=board,
        sources=src,
        prior=pin,
        reader=doc["weights"],
        cuts=doc["cuts"],
        warmup=warm,
        restore=elapsed,
        files=files,
        totals=totals,
        seconds=clock,
        unique=len(save.seen),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
