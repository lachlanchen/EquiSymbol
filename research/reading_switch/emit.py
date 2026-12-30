"""One process, one board, singleton calls with balanced ordering and no answer cache."""

from collections import Counter
import sys
from time import perf_counter_ns
from zipfile import ZipFile

import torch
from equisymbol import reading_switch as app
from research.stream_runtime import job
from research.screen_energy.readers import ledger
from research.ink_span.study import energy
from research.named_drawings.study import money
from . import inputs
from . import study as s
from .study import c


def assets():
    files = "reading_switch quick_reading turn_reader stream_camera setup_reader paper_reader paper_search line_capture visible_reply one_field scan_pixels sign_register alphabet_attention".split()
    return [
        "research/reading_switch/emit.py",
        "research/stream_runtime.py",
        "research/screen_energy/readers.py",
        "research/ink_span/study.py",
        "research/named_drawings/study.py",
        "research/train_stream_corpus.py",
        *["equisymbol/" + k + ".py" for k in files],
        "equisymbol/document_eye/pages.py",
        "radial/ilm/tokens.py",
        "radial/stream_exchange.py",
        "radial/stream_tape.py",
        "radial/stream_actions.py",
        c.check(app.SELECTOR.relative_to(app.ROOT), app.VISION),
        c.check(app.WEIGHTS.relative_to(app.ROOT) / "reader.json", app.LINES),
        "tools/ilm-ask",
        "equisymbol/ask_page.py",
    ]


def profile(model):
    separate = {
        k: ledger(r)
        for k, r in (
            ("native", model.native),
            ("general", model.companion),
            ("selector", model.selector),
        )
    }
    total = ledger(model)
    assert total["parameters"] == sum(x["parameters"] for x in separate.values())
    assert separate["selector"]["parameters"] == 13449
    assert (
        separate["general"]["parameters"] == 2127532032
        and 32e6 < separate["native"]["parameters"] < 33e6
    )
    return dict(
        total=total,
        models=separate,
        policy=app.ARMS,
        limit=app.LIMIT,
        text=app.TEXT,
        image=app.PICTURE,
    )


def packet(archive, keys, record):
    for a in (record.reply.answer, record.reply.original):
        if a is not None:
            h = app.tag(a.payload)
            if h not in keys:
                archive.writestr(h, a.payload)
                keys.add(h)


def run(model, calls, media, archive):
    output = []
    blocks = []
    keys = set()
    # First source of every workload. Include all predetermined methods.
    warm = [next(i for i, x in enumerate(calls) if x["family"] == f) for f in s.GROUPS]
    for i in warm:
        for label in s.ARMS:
            row = calls[i]
            ans = model.ask(row["question"], media[row["page"]], arm=label)
            output.append(
                dict(index=i, block=-1, method=label, ns=None, **ans.record())
            )
            packet(archive, keys, ans)
    torch.cuda.synchronize()
    print("warm", len(output), flush=True)
    for k, order, idx in s.blocks():
        for pos, label in enumerate(order):
            replies = []
            torch.cuda.synchronize()
            left = energy()
            start = perf_counter_ns()
            for i in idx:
                row = calls[i]
                q, p = row["question"], media[row["page"]]
                t = perf_counter_ns()
                reading = model.ask(q, p, arm=label)
                record = reading.record()
                torch.cuda.synchronize()
                dur = perf_counter_ns() - t
                replies.append(reading)
                output.append(dict(index=i, block=k, method=label, ns=dur, **record))
            elapsed = perf_counter_ns() - start
            right = energy()
            blocks.append(
                dict(
                    block=k,
                    position=pos,
                    method=label,
                    order=idx,
                    boundary=[left, right],
                    joules=money(left, right),
                    elapsed=elapsed,
                )
            )
            for a in replies:
                packet(archive, keys, a)
            del replies
        peak = torch.cuda.max_memory_allocated()
        if peak > 20 << 30 or archive.fp.tell() > 5 << 30:
            raise MemoryError("Execution budget")
        print("block", k, len(output), peak, len(keys), flush=True)
    assert len(output) == len(s.ARMS) * (s.N + len(warm))
    return output, blocks, len(keys)


def main(pin):
    t, b = s.begin("emit", *assets(), *inputs.binding(), c.check(s.file("source"), pin))
    calls, media = inputs.locked(pin)
    target = s.WORK / s.CARDS
    with job(0.82) as owner:
        assert owner.world == 1 and "4090" in torch.cuda.get_device_name()
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
        start = perf_counter_ns()
        model = app.Reader.load()
        torch.cuda.synchronize()
        restore = perf_counter_ns() - start
        weights = profile(model)
        print("restored", weights["total"]["parameters"], restore, flush=True)
        with ZipFile(target, "x") as archive:
            output, blocks, n = run(model, calls, media, archive)
        peak = torch.cuda.max_memory_allocated()
        assert peak <= 20 << 30
        board = dict(
            allocated=peak,
            reserved=torch.cuda.max_memory_reserved(),
            name=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            cuda=str(torch.version.cuda),
        )
    oh = c.rows(s.WORK / s.OUT, output)
    assert output == list(c.consume(s.WORK / s.OUT, oh))
    clock = c.rows(s.WORK / "clock.jsonl.gz", blocks)
    s.end(
        "emit",
        t,
        b,
        source=pin,
        files={s.CARDS: c.sha(target), s.OUT: oh, "clock.jsonl.gz": clock},
        packets=n,
        blocks=len(blocks),
        queries=len(output),
        warm=sum(x["ns"] is None for x in output),
        methods=Counter(x["method"] for x in output if x["block"] >= 0),
        weights=weights,
        restore_ns=restore,
        board=board,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
