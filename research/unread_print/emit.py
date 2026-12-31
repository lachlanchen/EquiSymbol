"""Run the three independent readers and both interventions. No target join."""

from collections import Counter
from time import perf_counter_ns as now
from zipfile import ZipFile
import sys
import torch

from equisymbol import ink_choice as ink
from research.ink_choice import study as fitted
from research.reading_switch import emit as shared
from research.stream_runtime import job
from . import study as s, media
from .study import c


def main(pin):
    t, b = s.next_stage(
        "emit",
        "media",
        pin,
        s.ROOT / "media.py",
        s.ROOT / "emit.py",
        c.check(fitted.file("fit"), s.WEIGHTS),
        fitted.NET,
        *shared.assets(),
    )
    fit = fitted.read("fit", s.WEIGHTS)
    rows, raw = media.inputs(pin)
    keys = set()
    saved = []
    with job(0.82) as system:
        assert system.world == 1 and "4090" in torch.cuda.get_device_name()
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
        start = now()
        net = ink.Reader.load(fit["sha"])
        torch.cuda.synchronize()
        ledger = shared.ledger(net)
        runtime = now() - start
        torch.cuda.synchronize()
        left = shared.energy()
        with ZipFile(s.WORK / s.MARKS, "x") as z:
            for j, (i, method, view, page, q) in enumerate(s.plan(rows)):
                question = raw[q] if rows[i]["screen"] else q
                pic = raw[page]
                torch.cuda.synchronize()
                mark = now()
                ans = net.ask(question, pic, arm=method)
                record = ans.record()
                torch.cuda.synchronize()
                ns = now() - mark
                shared.packet(z, keys, ans)
                saved.append(
                    dict(
                        index=i,
                        method=method,
                        view=view,
                        page=page,
                        question=c.digest(question),
                        ns=ns,
                        **record,
                    )
                )
                if j % 80 == 0:
                    print(
                        j,
                        i,
                        view,
                        method,
                        torch.cuda.max_memory_allocated(),
                        flush=True,
                    )
                    assert (
                        z.fp.tell() < 2 << 30
                        and torch.cuda.max_memory_allocated() < 20 << 30
                    )
        torch.cuda.synchronize()
        right = shared.energy()
        peak = torch.cuda.max_memory_allocated()
        assert peak < 20 << 30
        board = dict(
            allocated=peak,
            reserved=torch.cuda.max_memory_reserved(),
            bounds=[left, right],
            joules=shared.money(left, right),
            name=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
        )
    assert len(saved) == s.read("media", pin)["requests"]
    s.end(
        "emit",
        t,
        b,
        media=pin,
        fit=s.WEIGHTS,
        models=ledger,
        board=board,
        restore_ns=runtime,
        returns=len(saved),
        views=Counter(x["view"] for x in saved),
        replies=c.rows(s.WORK / s.ITEMS, saved),
        streams=c.sha(s.WORK / s.MARKS),
        packets=len(keys),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
