"""Take a whole, unmarked scan and pictured questions. No references or shelf."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import sys

import torch
from radial.stream_answers import respond
from radial.stream_drawing import Memory, visual_keys
from radial.stream_illustrator import restore, HERE
from radial.stream_raster import Tiles
from equisymbol import scan_alphabet as s
from research.inline_glyphs import traces

from . import choose as d

c = d.c
E = d.E
METHOD = E / "method.md"
REVIEW = E / "review.json"
SHELF = c.BASE / "visual-library" / "fit.json"
SPLIT = c.BASE / "inline-glyphs" / "split.json"
ROOT = Path("equisymbol")
ACTIONS = ("compact", *s.VIEWS)
MIXED = ("horizontal", "vertical", "spelling")
PALETTE = "d81d3c7ca1749f60718dec6b309125b5611aed20cdd8c124e1bd5ec4d1f2fea7"
RECORDS = "outputs.jsonl.gz"
PACKETS = "packets.zip"


def pins(method, source, review, page, split):
    return {
        str(k): v
        for k, v in (
            (METHOD, method),
            (d.OUT, source),
            (REVIEW, review),
            (SHELF, page),
            (SPLIT, split),
            (s.MOUNT, s.EXPECTED),
        )
    }


def source_data(stamps):
    c.verify(stamps)
    source = c.read(d.OUT)
    c.verify(source["bindings"])
    review = c.read(REVIEW)
    c.verify(review["bindings"])
    assert review["bindings"][str(d.OUT)] == stamps[str(d.OUT)]
    assert len(source["cases"]) == 64
    return source


def implementation():
    human = ROOT / "visual_dialogue"
    return c.pins(
        [d.R / (x + ".py") for x in ("choose", "capture", "seal", "grade")]
        + [
            ROOT / "scan_alphabet.py",
            ROOT / "visible_reply.py",
            c.R / "common.py",
            c.R / "responses.py",
            "research/inline_glyphs/traces.py",
        ]
        + [
            human / (x + ".py")
            for x in (
                "runtime",
                "session",
                "exchange",
                "ink",
                "reference",
                "library",
                "volume",
                "columns",
                "inline",
                "inline_reading",
                "network",
                "prompt",
            )
        ]
        + [
            "radial/stream_" + x + ".py"
            for x in (
                "drawing",
                "illustrator",
                "answers",
                "caption",
                "folio",
                "plate",
                "routing",
                "imprint",
                "raster",
            )
        ]
    )


def folder(arm):
    if arm not in ACTIONS:
        raise ValueError("Invalid view")
    return d.W / "answers" / arm


def output(arm):
    return E / (arm + ".json")


def palette():
    return Tiles.load(Path("models/glyph-stream/tiles"), expected=PALETTE)


def questions(tiles, ordinal, arm):
    return [
        (q["prompt"], s.Folio.typed(q["question"], tiles).strip_labels())
        for q in d.inputs(ordinal)[: 8 if arm in MIXED else 6]
    ]


def save(z, seen, payload):
    h = c.digest(payload)
    if h not in seen:
        rec = ZipInfo(h + ".eqg")
        rec.compress_type = ZIP_DEFLATED
        z.writestr(rec, payload)
        seen.add(h)
    return h


def compact_reader(camera):
    lens = SimpleNamespace(print_reader=SimpleNamespace(caption=camera.words))
    return restore(lens, HERE, "search")


def memory(pointer, leaf):
    bank = s.Folio(tuple(it.original.anonymous() for it in leaf.items))
    keys = visual_keys(
        pointer.caption_net, leaf.plane, [it.original.box for it in leaf.items]
    )
    return Memory(bank, range(len(bank)), keys)


def small(z, seen, pointer, mem, q):
    ans = respond(mem, pointer.signals(q))
    if ans is None:
        return dict(stop="unresolved")
    packet = s.Carrier.make(s.lexicon(), ans.visual.strip_labels())
    return dict(
        record=ans.receipt(), packet=save(z, seen, packet.payload), stop="complete"
    )


def large(z, seen, request, reply):
    if isinstance(reply, s.inline.Mixed):
        archive = traces.archive(z, seen, reply)
    else:
        archive = dict(
            record=reply.record(), packet=save(z, seen, reply.packet.payload)
        )
    return dict(archive, question=request.hash)


def tick(with_gpu):
    if with_gpu:
        torch.cuda.synchronize()
    return perf_counter()


@torch.inference_mode()
def page(z, seen, png, ordinal, arm, camera, tiles, engine):
    gpu = arm != "compact"
    t0 = tick(gpu)
    leaf = camera.read(png)
    t1 = tick(gpu)
    requests = questions(tiles, ordinal, arm)
    record = dict(
        ordinal=ordinal,
        source=c.digest(png),
        camera=leaf.evidence(),
        prompts=[h for h, f in requests],
        questions=[f.fingerprint for h, f in requests],
        board=None,
        outputs=[],
    )
    jobs = [q for h, q in requests]
    if leaf.status != "ready":
        record["outputs"] = [None] * len(jobs)
        t2 = t3 = t4 = tick(gpu)
    elif not gpu:
        mem = memory(engine, leaf)
        t2 = tick(gpu)
        record["outputs"] = [small(z, seen, engine, mem, q) for q in jobs]
        t3 = t4 = tick(gpu)
    else:
        model, update, writer = engine
        board = leaf.arrange(arm)
        record["board"] = s.ink.visual_hash(board.render()[0])
        t2 = tick(gpu)
        ordinary = s.write(model, update, writer, board, jobs[:6])
        record["outputs"] = [large(z, seen, *out) for out in ordinary]
        t3 = tick(gpu)
        if arm in MIXED:
            mixed = s.write(model, update, writer, board, jobs[6:], mixed=True)
            record["outputs"].extend(large(z, seen, *out) for out in mixed)
        t4 = tick(gpu)
    assert len(jobs) == len(record["outputs"])
    record["time"] = dict(camera=t1 - t0, arrange=t2 - t1, named=t3 - t2, mixed=t4 - t3)
    return record


def count(net):
    return sum(p.numel() for p in net.parameters()) if net is not None else 0


def collect(arm, device, source):
    camera = s.Camera.load(recognize=arm in ("spelling", "compact"))
    tiles = palette()
    components = dict(camera=camera.parameters)
    if arm == "compact":
        engine = compact_reader(camera)
        components["ink_question"] = count(engine.net)
        assert components["ink_question"] == 55262
        base = None
    else:
        net = s.runtime.load("untouched", device=device)
        page_pin = c.read(SHELF)["weights"]
        split_pin = c.read(SPLIT)["weights"] if arm in MIXED else None
        update, writer = s.adapters(net, page_pin, split_pin)
        engine = (net, update, writer)
        base = net.about
        components.update(
            **base["components"],
            page_readout=count(update),
            mixed_readout=count(writer),
        )
    home = folder(arm)
    home.mkdir(parents=True, exist_ok=False)
    seen = set()
    outputs = []
    statuses = Counter()
    times = Counter()
    print("reader", arm, components, flush=True)
    with ZipFile(home / PACKETS, "x") as z:
        for i, r in enumerate(source["cases"]):
            png = d.plates.available(r).read_bytes()
            assert len(outputs) == i == r["ordinal"] and c.digest(png) == r["png"]
            rec = page(z, seen, png, i, arm, camera, tiles, engine)
            assert rec["prompts"] == r["questions"][: len(rec["outputs"])]
            outputs.append(rec)
            times.update(rec["time"])
            statuses[rec["camera"]["status"]] += 1
            if i == 0 or (i + 1) % 8 == 0:
                print(
                    "captured",
                    arm,
                    i + 1,
                    dict(statuses),
                    round(sum(times.values()), 3),
                    flush=True,
                )
    mem = 0 if device == "cpu" else torch.cuda.max_memory_allocated()
    assert mem < 19 << 30
    return dict(
        arm=arm,
        base=base,
        seconds=dict(times),
        components=components,
        parameters=sum(components.values()),
        pages=len(outputs),
        requests=sum(len(p["outputs"]) for p in outputs),
        statuses=dict(statuses),
        packets=len(seen),
        max_allocated=mem,
        files={
            RECORDS: c.rows(home / RECORDS, outputs),
            PACKETS: c.sha(home / PACKETS),
        },
    )


def main(arm, *keys):
    start = c.start()
    assert not output(arm).exists() and not folder(arm).exists()
    stamps = pins(*keys)
    source = source_data(stamps)
    binding = {**stamps, **implementation()}
    with s.runtime.machine("cpu" if arm == "compact" else "0") as device:
        result = collect(arm, device, source)
    c.verify(binding)
    result.update(bindings=binding, cost=c.cost(start))
    print("captured", arm, c.save(output(arm), result), result["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
