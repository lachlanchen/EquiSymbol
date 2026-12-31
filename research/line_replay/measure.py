"""Raw PNG through both glyph packets. No page data or recognition result is cached."""

import os
import sys
from pathlib import Path
from time import perf_counter_ns as now
import torch
from research.quick_reading import measure as m, study as s
from equisymbol.line_replay import Reader, decoder
from research.visual_dialogue import common as c

ROOT = c.BASE / "line-replay"
PRIVATE = c.HOME / "line-replay"
CODE = Path("research/line_replay")
RULE = "35308171e62fb695924857532fde40266f42ae40f4f75ba4534fb088dd74bd92"
ORIGINAL = "d50e080f96bb676cc70edbc9091a3c71eb3aece1035caf7b9023a985dcef2119"
ARMS = ("indexed", "image", "graph")
TABLE = "blocks.jsonl.gz"


def prior():
    return s.read("gpu", ORIGINAL)


def begin(name):
    t = c.start()
    os.umask(0o077)
    assert int(c.cost(t)["memory.max"]) <= 16 << 30
    assert not (ROOT / (name + ".json")).exists()
    PRIVATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert not PRIVATE.is_symlink() and PRIVATE.stat().st_mode & 0o077 == 0
    original = prior()
    related = [CODE / (k + ".py") for k in ("__init__", "measure", "check")]
    return t, c.pins(
        [
            *related,
            "equisymbol/line_replay.py",
            "equisymbol/screen_rgb.cpp",
            "tests/test_line_replay.py",
            "tests/test_line_replay_clock.py",
            *original["bindings"],
            c.check(ROOT / "protocol.md", RULE),
            c.check(s.A / "gpu.json", ORIGINAL),
        ]
    )


def finish(t, b, name, **fields):
    c.verify(b)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    pin = c.save(
        ROOT / (name + ".json"), dict(stage=name, bindings=b, cost=cost, **fields)
    )
    print(name, pin, flush=True)


def verify_sheet(views):
    start = now()
    details = []
    for sheet in views:
        original, proposed = m.fields(sheet)
        details.append(
            (
                sheet.region(0, len(sheet)),
                list(sheet.inserted),
                original.fingerprint,
                proposed.fingerprint,
            )
        )
    return now() - start, m.stamp(details)


def run(queries, media, reader, export):
    sync = torch.cuda.synchronize
    sync()
    begin = s.old.energy.energy()
    batch = []
    start = now()
    for y in queries:
        p, q = media[y["page"]], media[y["question"]]
        sync()
        tic = now()
        try:
            if p is None or q is None:
                raise ValueError("Missing screen")
            response = m.through(reader, p, q)
        except ValueError as exc:
            response = (dict(stop="unavailable", message=str(exc), text=None), None)
        sync()
        batch.append((now() - tic, response))
    wall = now() - start
    board = s.old.energy.measure(begin)
    assert board["allocated"] < 23 << 30 and board["joules"] > 0
    out = []
    for y, (dt, response) in zip(queries, batch, strict=True):
        saved = m.replay(response, False)
        if export and response[1] is not None:
            ss = response[1][1]
            saved["extract"], saved["cuts"] = verify_sheet(
                (ss.observed, ss.last_picture)
            )
        out.append(dict(call=m.stamp(y), ns=dt, **saved))
    return dict(wall=wall, board=board, calls=out)


def sequence(rep, block):
    i = (rep + block) % 3
    return ARMS[i:] + ARMS[:i]


def main(pin):
    t, b = begin("measure")
    assert pin == ORIGINAL and not (PRIVATE / TABLE).exists()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized() and torch.cuda.device_count() == 1
    assert "4090" in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(0.94, 0)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    ref = s.old.read("lines", s.REFERENCE)
    qs, media = m.original.queries(ref["render"])
    blocks = m.partition(qs, True)
    start = now()
    core, eager = m.images.native("cuda:0", True)
    table = eager.sensor
    arms = dict(indexed=m.Reader(core, table, indexed=True))
    torch.cuda.synchronize()
    loaded = now()
    lib, binary = decoder()
    if lib is None:
        raise RuntimeError("No RGB specialization")
    arms["image"] = Reader(core, table, graphs=False)
    arms["graph"] = Reader(core, table)
    torch.cuda.synchronize()
    ready = now()
    recorded = []
    for key, reader in arms.items():
        recorded.append(
            dict(
                arm=key,
                view="warm",
                rep=-1,
                block=-1,
                **run(qs["warm"], media, reader, False),
            )
        )
    warm = arms["graph"].usage()
    for rep in range(3):
        for k, block in enumerate(blocks):
            for key in sequence(rep, k):
                for view, rows in block.items():
                    rec = run(rows, media, arms[key], rep == 0)
                    recorded.append(dict(arm=key, view=view, block=k, rep=rep, **rec))
            print(
                rep,
                k,
                arms["graph"].usage()["circuits"],
                [round(y["wall"] / 1e9, 3) for y in recorded[-6::2]],
                flush=True,
            )
    usage = {k: arms[k].usage() for k in ARMS[1:]}
    turns = [
        {k: m.compare_turns(block, media, reader) for k, reader in arms.items()}
        for block in blocks
    ]
    sha = c.rows(PRIVATE / TABLE, recorded)
    assert list(c.consume(PRIVATE / TABLE, sha)) == recorded
    assert (PRIVATE / TABLE).stat().st_size < 1 << 30
    finish(
        t,
        b,
        "measure",
        cpp=binary,
        sha=sha,
        file=TABLE,
        turns=turns,
        blocks=len(blocks),
        usage=usage,
        warm=warm,
        load_ns=loaded - start,
        extra_ns=ready - loaded,
        precision=torch.get_float32_matmul_precision(),
        torch=str(torch.__version__),
        counts={
            arm: sum(
                len(record["calls"]) for record in recorded if record["arm"] == arm
            )
            for arm in ARMS
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
