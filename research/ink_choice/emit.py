"""Run three genuine readings on every mixed page, then on the paired typed input."""

from collections import Counter
from time import perf_counter_ns, perf_counter
from zipfile import ZipFile
import sys
import torch

from equisymbol import ink_choice as ink
from research.reading_switch import emit as old, inputs
from research.two_questions import reserve as both
from research.stream_runtime import job
from . import study as s
from .study import c


def typed(docs):
    by = [d for d in docs if d["family"] == "printed"]
    out = []
    for i, (x, y) in enumerate(
        zip(both.sources(both.s.read("source", old.s.TW)), by, strict=True)
    ):
        assert (
            x["id"] == y["id"]
            and y["part"] == i
            and x["questions"][y["slot"]] == y["question"]
        )
        slot = 1 - y["slot"]
        out.append(
            dict(
                **{
                    **y,
                    "question": x["questions"][slot],
                    "slot": slot,
                    "passage": x["passage"],
                }
            )
        )
    assert len(out) == 256
    return out


def run_typed(net, rows, z):
    items = []
    keys = set()
    for i, row in enumerate(rows):
        marked = ink.pages.observe(row["passage"]).marks
        marker = ink.pages.tag(marked.payload)
        assert marked.payload == ink.pages.observe(marked.payload).marks.payload
        for arm in old.s.ARMS:
            torch.cuda.synchronize()
            t = perf_counter_ns()
            result = net.ask(row["question"], row["passage"], arm=arm)
            record = result.record()
            torch.cuda.synchronize()
            items.append(
                dict(
                    index=i, method=arm, ns=perf_counter_ns() - t, page=marker, **record
                )
            )
            old.packet(z, keys, result)
        if (i + 1) % 8 == 0:
            print("direct", i + 1, len(keys), flush=True)
    return items, len(keys)


def main(pin):
    t, b = s.begin(
        "emit",
        s.ROOT / "emit.py",
        s.NET,
        *old.assets(),
        *inputs.binding(),
        c.check(s.file("fit"), pin),
        c.check(old.s.file("source"), s.SOURCE),
    )
    fit = s.read("fit", pin)
    docs, raw = inputs.locked(s.SOURCE)
    direct = typed(docs)
    files = {}
    mixed = s.WORK / "mixed.zip"
    stream = s.WORK / "direct.zip"
    with job(0.82) as owner:
        assert owner.world == 1 and "4090" in torch.cuda.get_device_name()
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
        start = perf_counter_ns()
        net = ink.Reader.load(fit["sha"])
        torch.cuda.synchronize()
        restore = perf_counter_ns() - start
        parts = {
            k: old.ledger(getattr(net, k))
            for k in ("native", "companion", "selector", "direct")
        }
        ledger = old.ledger(net)
        assert ledger["parameters"] == sum(d["parameters"] for d in parts.values())
        assert (
            parts["selector"]["parameters"]
            == parts["direct"]["parameters"]
            == ink.PARAMETERS
        )
        print("loaded", ledger["parameters"], restore, flush=True)
        with ZipFile(mixed, "x") as archive:
            replies, clocks, n = old.run(net, docs, raw, archive)
        first = c.cost(t)["wall_s"]
        assert first < 4800
        second_start = perf_counter()
        with ZipFile(stream, "x") as archive:
            answers, m = run_typed(net, direct, archive)
        second = perf_counter() - second_start
        assert second < 2700
        peak = torch.cuda.max_memory_allocated()
        assert peak < 20 << 30
        board = dict(
            allocated=peak,
            reserved=torch.cuda.max_memory_reserved(),
            name=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
        )
    for label, data in (("photo", replies), ("clock", clocks), ("typed", answers)):
        leaf = label + ".jsonl.gz"
        files[leaf] = c.rows(s.WORK / leaf, data)
        assert list(c.consume(s.WORK / leaf, files[leaf])) == data
    for path in (mixed, stream):
        files[path.name] = c.sha(path)
    s.end(
        "emit",
        t,
        b,
        source=s.SOURCE,
        fit=pin,
        weights=dict(total=ledger, models=parts),
        board=board,
        files=files,
        restore_ns=restore,
        photo_s=first,
        direct_s=second,
        packets=[n, m],
        methods=Counter(x["method"] for x in replies if x["block"] >= 0),
        queries=len(replies),
        warm=12,
        typed=len(answers),
        blocks=len(clocks),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
