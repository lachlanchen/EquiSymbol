"""Preserve all anonymous drawing results on the original page assay."""

import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from radial import stream_small_canvas as paint
from research import emit_stream_page_fill as old
from research import reserve_stream_page_fill as source
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write

ROOT = Path("evidence/stream-v1/page-encoder/glance/restoration/")
LOCAL = Path(".local/stream-v1/page-encoder/glance/restoration/")
ROSTER = "fb76122f1f3c3beb8878b61744f8b39fa2477df384cd626efce6e2ef99175cd2"
PROTOCOL = "046606c29f4c4ec85c923be84888658379b1bd3cd989437185c26b7374dc1357"
OLD = "bb60c6bdddec9dcb9f2d206dca3cdb0748bc0f64510806906a80ee0dcea6c8e7"
GRADE = "de5b7fa8be195ddef987a56fc491083745babfe83078998f81fad6ceee9fd948"
FREEZE = ROOT / "freeze.json"
PARTS = tuple(paint.FOLDER / (name + ".safetensors") for name in paint.PARTS)
CODE = (
    "research/emit_small_canvas.py",
    "research/check_small_canvas.py",
    "radial/stream_small_canvas.py",
    "research/project_stream_canvas.py",
    "radial/fill_small.py",
    "radial/stream_glance.py",
    "radial/stream_thumbnail.py",
    "radial/stream_thumbnail.cpp",
    "research/replay_stream_page_fill.py",
    "research/emit_stream_page_fill.py",
    "research/reserve_stream_page_fill.py",
    "research/stream_exam_kit.py",
)
ARMS = paint.PRETRAIN


def bind(rule):
    if not __debug__ or sha(ROOT / "protocol.md") != PROTOCOL or rule != PROTOCOL:
        raise ValueError("Verify the comparison before executing")
    assert sha(source.ROSTER) == ROSTER and sha(old.FREEZE) == OLD
    assert sha(source.PUB / "result.json") == GRADE
    assert all(sha(f) == paint.PARTS[f.stem] for f in PARTS)
    for arm, pin in paint.TERMINALS.items():
        fit = ROOT.parent / f"paint-{arm}.json"
        assert sha(fit) == pin
        info = read(fit)
        assert sha(info["file"]) == info["weights"]
    return dict(
        protocol=rule,
        previous=OLD,
        roster=ROSTER,
        old_grade=GRADE,
        terminal=paint.TERMINALS,
        parts=paint.PARTS,
        code={k: sha(k) for k in CODE},
    )


def fetch(freeze):
    if not __debug__ or not freeze or sha(FREEZE) != freeze:
        raise ValueError("Authenticate both renderings and all three observers")
    meta = read(FREEZE)
    assert meta["binding"] == bind(PROTOCOL) and tuple(meta["arms"]) == ARMS
    cases = source.enrolled(ROSTER)
    assert len(cases) == 384
    all_rows = {}
    for arm, run in meta["arms"].items():
        folder = LOCAL / "raw" / arm
        assert run["files"] == {k: sha(folder / k) for k in old.RAW}
        rows = list(load_rows(folder / old.RAW[1], run["files"][old.RAW[1]]))
        assert len(rows) == run["pages"] == 2 * len(cases)
        for i, row in enumerate(rows):
            assert (row["index"], row["view"], row["rank"]) == (
                i // 2,
                source.VIEWS[i % 2],
                cases[i // 2]["rank"],
            )
            assert tuple(row["calls"]) == old.ARMS
        all_rows[arm] = rows
    return meta, cases, all_rows


def main(rule):
    start = perf_counter()
    root = cpu()
    registration = bind(rule)
    cases = source.enrolled(ROSTER)
    if len(cases) != 384 or FREEZE.exists() or (LOCAL / "raw").exists():
        raise ValueError("Original page schedule only, no overwrite")
    _, codec = source.source.lexicon()
    t = perf_counter()
    reader = paint.interpreter()
    meta = dict(
        binding=registration,
        interpreter=perf_counter() - t,
        names=sum(p.numel() for p in reader.net.parameters()),
        arms={},
    )
    with TemporaryDirectory(dir=LOCAL) as stage:
        store = Path(stage) / "raw"
        for arm in ARMS:
            out = store / arm
            out.mkdir(parents=True)
            t = perf_counter()
            painter = paint.Restorer.load(arm, compiled=True)
            load = perf_counter() - t
            params = sum(p.numel() for m in (painter.net, painter.canvas) for p in m.parameters())
            times = Counter()
            rows = []
            with ZipFile(source.PACKET) as book, ZipFile(out / old.RAW[0], "x") as dst:
                for i, r in enumerate(cases):
                    for v in source.VIEWS:
                        page = source.load_page(book, r, v)
                        sites = tuple(r["holes"][v])
                        answer = old.execute(page, sites, painter, reader, codec, dst, f"{i}/{v}", times)
                        rows.append(dict(index=i, view=v, rank=r["rank"], **answer))
                    if (i + 1) % 64 == 0:
                        print(arm, len(rows), round(perf_counter() - start, 1), flush=True)
            save_rows(out / old.RAW[1], rows)
            info = read(ROOT.parent / f"paint-{arm}.json")
            meta["arms"][arm] = dict(
                pages=len(rows),
                parameters=params,
                load=load,
                rendering_bytes=info["bytes"] + PARTS[0].stat().st_size,
                interpreter_bytes=PARTS[1].stat().st_size,
                weights=painter.weights,
                native=painter.sensor.digest,
                seconds=times,
                files={k: sha(out / k) for k in old.RAW},
            )
            del painter
        assert registration == bind(rule)
        meta["cost"] = receipt(root, start)
        assert not meta["cost"]["swap_bytes"] and meta["cost"]["seconds"] <= 3600
        store.rename(LOCAL / "raw")
        write(FREEZE, meta)
    print("sealed", sha(FREEZE), meta["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
