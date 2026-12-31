"""Replay the exact service call for every panel address, with a single resident companion."""

import sys
import json
from pathlib import Path
from time import perf_counter
import torch
from . import study as s
from .study import c
from equisymbol.day.desk import Desk
from equisymbol import immediate as wire
from equisymbol import reading_switch as sw

MODES = ("2b", "8b")


def form(x):
    if x is None:
        return None
    if isinstance(x, Path):
        return dict(kind="pixels", data=wire.encode(x.read_bytes()))
    return dict(kind="text", data=x)


def prepare(pin):
    for i, a in enumerate(s.current(pin)):
        yield "instruction", str(a["key"]), i, 0, "ask", a["prompt"], None
    for i, (name, page, items) in enumerate(s.office()):
        if isinstance(items, dict):
            yield "page", name, i, 0, "read", items["question"], page
            if name.endswith("-mixed"):
                yield "lines", name, i, 0, "native", items["question"], page
        else:
            for turn, x in enumerate(items):
                yield "office", name, i, turn, "ask", x[0], page


def decode(x):
    import base64

    return base64.b64decode(x, validate=True)


def generate(model, pin):
    trace = {}
    for z, (kind, name, i, j, mode, q, page) in enumerate(prepare(pin)):
        address = (kind, name)
        payload = dict(
            mode=mode, question=form(q), page=form(page), history=trace.get(address, [])
        )
        chunks = []
        t = perf_counter()
        row = model.answer(payload, chunks.append)
        torch.cuda.synchronize()
        elapsed = perf_counter() - t
        data = row["reading"]
        reply = data["reply"]
        assert (row["model"] == "native") == (reply["engine"] == "native")
        answer = reply["text"]
        stream = 0
        streams = {}
        for field in ("answer", "original"):
            record = reply[field]
            if record is not None:
                fields = row["images"][field]
                assert record["sha"] == c.digest(decode(fields["eqg"]))
                ink = sw.observe(decode(fields["eqg"])).marks
                if field == "answer":
                    assert sw.spelling(ink) == answer
                streams[field] = fields
                stream += len(decode(fields["eqg"]))
        if kind == "office":
            assert len(payload["history"]) == j
            if j == 0:
                trace[address] = [dict(question=form(q), answer=answer)]
        if z % 8 == 0:
            print(
                kind,
                z,
                round(elapsed, 3),
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
        assert torch.cuda.max_memory_allocated() < 22.6 * (1 << 30)
        if chunks:
            assert answer.startswith(chunks[-1]) or chunks[-1].endswith("\ufffd")
        yield dict(
            set=kind,
            name=name,
            index=i,
            turn=j,
            query=c.digest(json.dumps(payload, sort_keys=True)),
            wall=elapsed,
            bytes=stream,
            partial=len(chunks),
            **{k: v for k, v in row.items() if k != "images"},
            images=streams,
        )


def main(size, pin):
    assert size in MODES and torch.cuda.device_count() == 1
    parent = s.read("2b", pin) if size == "8b" else None
    source = pin if parent is None else parent["inputs"]
    pre = s.read("inputs", source)
    t, b = s.begin(
        size,
        s.ROOT / "emit.py",
        s.CODE / "desk.py",
        s.file("inputs"),
        *([s.file("2b")] if parent else []),
        "equisymbol/reading_switch.py",
        "equisymbol/immediate.py",
        "equisymbol/quick_reading.py",
        "equisymbol/turn_reader.py",
        "equisymbol/stream_camera.py",
        "equisymbol/ink_choice.py",
        "equisymbol/page_auto.py",
        "equisymbol/visible_reply.py",
        "equisymbol/visual_dialogue/print_run.py",
        "research/reading_field/fetch.py",
        "radial/stream_folio.py",
        "radial/ilm/tokens.py",
        "equisymbol/ask_page.py",
    )
    assert len(pre["tasks"]) == 95
    torch.cuda.reset_peak_memory_stats()
    mark = perf_counter()
    net = Desk.load(size)
    seconds = perf_counter() - mark
    brief = net.about()
    print("ready", size, round(seconds, 3), torch.cuda.memory_allocated(), flush=True)
    clock = perf_counter()
    all_ = c.rows(s.WORK / (size + ".jsonl.gz"), generate(net, source))
    elapsed = perf_counter() - clock
    from collections import Counter

    rows = list(c.consume(s.WORK / (size + ".jsonl.gz"), all_))
    count = Counter(x["set"] for x in rows)
    assert count == dict(instruction=95, page=21, office=24, lines=12)
    assert torch.cuda.max_memory_allocated() < 22.6 * (1 << 30)
    s.end(
        size,
        t,
        b,
        parent=pin,
        inputs=source,
        model=brief,
        counts=count,
        archive=all_,
        restore_seconds=seconds,
        run_seconds=elapsed,
        board=torch.cuda.get_device_name(),
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        revision=torch.__version__,
        parameters=sum(p.numel() for p in net.core.companion.model.parameters()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
