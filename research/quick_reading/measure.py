"""Rotate one shared interpreter over matched blocks. No labels or extra inference models."""

from collections import defaultdict
import os
import sys
from time import perf_counter_ns as now
import orjson
import torch
from research.screen_energy import emit as original, readers
from research.stream_camera import emit as images
from equisymbol.quick_reading import Reader
from . import study as s
from .study import c


def stamp(data):
    return c.digest(orjson.dumps(data, option=orjson.OPT_SORT_KEYS))


def put(data, small=False):
    return c.digest(data)


def details(event):
    if event is None:
        return None, None
    return stamp({k: v for k, v in event.items() if k != "probability"}), event[
        "probability"
    ]


def project(saved):
    a, p = details(saved["trace"])
    return dict(output=stamp(saved["reply"]), details=a, probability=p)


def fields(seen):
    n = len(seen)
    a = seen.stream(0, n)
    b = seen.stream(0, n, proposed=True)
    return a, b


def deliver(board):
    t = now()
    result = tuple(fields(x) for x in board)
    ns = now() - t
    return ns, stamp([[a.fingerprint, b.fingerprint] for a, b in result])


def through(reader, page, question):
    session = reader.open(page)
    step = session.ask(question)
    original, surface = step.output.packets()
    assert step.turns == 1 and not step.previous
    text = None if surface.unidentified else "".join(surface.characters)
    value = dict(
        text=text,
        stop="complete",
        raw=c.digest(original.payload),
        reading=c.digest(surface.payload),
    )
    return value, (step, session)


def replay(saved, full):
    value, memo = saved
    rec = dict(output=stamp(value), details=None, probability=None)
    if memo is not None:
        step, session = memo
        if full:
            rec["extract"], rec["cuts"] = deliver(
                (session.observed, session.last_picture)
            )
        trace = readers.Lines.trace(value, (step, session.last_picture), put)
        rec["details"], rec["probability"] = details(trace)
        rec["length"] = len(session.observed)
        rec["inserted"] = stamp(
            [session.observed.inserted, session.last_picture.inserted]
        )
    return rec


def no_sync():
    pass


def run(items, data, reader, gpu, *, extract):
    ensure = torch.cuda.synchronize if gpu else no_sync
    ensure()
    start = s.old.energy.energy() if gpu else None
    events = []
    tic = now()
    for row in items:
        p, q = data[row["page"]], data[row["question"]]
        ensure()
        t = now()
        try:
            if p is None or q is None:
                raise ValueError("Missing screen")
            one = through(reader, p, q)
        except ValueError as e:
            one = (dict(stop="unavailable", message=str(e), text=None), None)
        ensure()
        ns = now() - t
        events.append((ns, one))
    duration = now() - tic
    power = s.old.energy.measure(start) if gpu else None
    if gpu:
        assert power["allocated"] < 23 << 30 and power["joules"] > 0
    output = []
    for item, (ns, saved) in zip(items, events, strict=True):
        probe = (
            extract and item["slot"] == 0 and item["position"] == items[0]["position"]
        )
        out = replay(saved, probe)
        output.append(dict(call=stamp(item), ns=ns, **out))
    return dict(board=power, wall=duration, calls=output)


def partition(queries, gpu):
    contiguous = defaultdict(dict)
    for name in s.VIEWS:
        for item in queries[name]:
            i = item["position"]
            contiguous[i].setdefault(name, []).append(item)
    assert list(contiguous) == list(range(192))
    chosen = []
    seen = defaultdict(int)
    for pos, v in contiguous.items():
        corpus = v["intact"][0]["corpus"]
        if gpu or seen[corpus] < 8:
            chosen.append(pos)
        seen[corpus] += 1
        assert len(v["intact"]) == 4 and len(v["other"]) == 1
    assert len(seen) == 2 and len(chosen) == (192 if gpu else 16)
    width = 16 if gpu else 8
    return [
        {
            view: sum([contiguous[p][view] for p in chosen[j : j + width]], [])
            for view in s.VIEWS
        }
        for j in range(0, len(chosen), width)
    ]


def order(rep, block):
    k = (rep + block) % 3
    return s.METHODS[k:] + s.METHODS[:k]


def compare_turns(block, pixels, reader):
    replies = []
    for layout in original.render.VIEWS:
        first, second = [r for r in block["intact"][:4] if r["view"] == layout]
        assert (
            first["page"] == second["page"]
            and first["slot"] == 0
            and second["slot"] == 1
        )
        try:
            if any(
                key is None
                for key in (first["page"], first["question"], second["question"])
            ):
                raise ValueError("Missing screen")
            session = reader.open(pixels[first["page"]])
            for rec in [first, second]:
                step = session.ask(pixels[rec["question"]])
                item = images.packet(step, put, session.last_picture)
                a, p = details(item)
                replies.append(dict(details=a, probability=p))
        except ValueError as exc:
            replies.append(dict(error=str(exc)))
    return replies


def main(device, pin):
    gpu = device == "gpu"
    assert gpu or device == "cpu"
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("-1", ""))
    assert pin == s.REFERENCE
    ref = s.old.read("lines", pin)
    t, b = s.begin(device, *ref["bindings"])
    torch.set_num_threads(1)
    if gpu:
        assert not torch.cuda.is_initialized() and torch.cuda.device_count() == 1
        assert "4090" in torch.cuda.get_device_name(0)
        torch.cuda.set_per_process_memory_fraction(0.94, 0)
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
    jobs, pixels = original.queries(ref["render"])
    blocks = partition(jobs, gpu)
    arms = {}
    t0 = now()
    core, arms["eager"] = images.native("cuda:0" if gpu else "cpu", gpu)
    for name in s.METHODS[1:]:
        arms[name] = Reader(core, arms["eager"].sensor, indexed=name == "indexed")
    if gpu:
        torch.cuda.synchronize()
    setup = now() - t0
    recorded = []
    for name in s.METHODS:
        entry = run(jobs["warm"], pixels, arms[name], gpu, extract=False)
        recorded.append(dict(view="warm", arm=name, block=-1, rep=-1, **entry))
    for rep in range(3 if gpu else 1):
        for j, block in enumerate(blocks):
            for name in order(rep, j):
                for view, items in block.items():
                    out = run(items, pixels, arms[name], gpu, extract=view == "intact")
                    recorded.append(dict(view=view, arm=name, block=j, rep=rep, **out))
            print(
                device,
                rep,
                j,
                [round(r["wall"] * 1e-9, 3) for r in recorded[-6::2]],
                flush=True,
            )
    turns = [
        {k: compare_turns(block, pixels, reader) for k, reader in arms.items()}
        for block in blocks
    ]
    file = device + ".jsonl.gz"
    saved = c.rows(s.W / file, recorded)
    assert list(c.consume(s.W / file, saved)) == recorded
    s.finish(
        device,
        t,
        b,
        file=file,
        sha=saved,
        setup_ns=setup,
        blocks=len(blocks),
        turns=turns,
        examples=sum(len(r["calls"]) for r in recorded),
        torch=str(torch.__version__),
        matmul=torch.get_float32_matmul_precision(),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
