"""Fresh processes, real ink re-entry, erasure and an out-of-alphabet insert."""

from __future__ import annotations

import sys
import json
import re
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter

from radial import stream_page_fill as fill, fill_glyphs as app
from radial import stream_unlabelled_reader as sensor
from radial.stream_exchange import loads
from radial.stream_folio import Folio, Glyph, png
from radial.stream_ink_sheet import unpack
from radial.stream_selection_base import lexicon
from radial.stream_open_print import OpenPrint
from radial.stream_shaping import Shaper
from research import replay_stream_page_fill as benchmark
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

HOME = Path(".local/stream-v1/page-encoder/interface")
OUT = fill.ROOT_DOC / "interface"
STUDY = "608aa282935d46ab90812fe997f8a2294ec6f576ad4c9ccf88a20f87f83a20df"
PAPER = Path(".local/stream-v1/open-print/interface/page.png")
SCRIPT = "radial/desk/canvas.js"
CODE = (
    SCRIPT,
    "radial/fill_glyphs.py",
    "radial/stream_page_fill.py",
    "research/replay_stream_fill_command.py",
    "radial/stream_shaping.py",
    "radial/stream_open_print.py",
    "radial/stream_ink_sheet.py",
    "radial/stream_unlabelled_reader.py",
    "radial/stream_exchange.py",
    "radial/stream_folio.py",
)
PAPER_SHA = "78fcf464e68a51a7ad044b6e6f7a88b903db46e384acc60cbcbfd31b94288da5"
RESULT = OUT / "cli.json"


def same(page, output, joint, name):
    actual = Folio.join([p.read_bytes() for p in sorted(output.glob(name + "-*.png"))]).strip_labels()
    assert actual == unpack((output / (name + ".html")).read_bytes()).strip_labels() == page
    eq = output / (name + ".eqg")
    if joint is not None:
        coded = joint.read(loads(eq.read_bytes(), joint))
        assert coded.cells.strip_labels() == actual and all(not i and not j for i, j in coded.errors)
    else:
        assert not eq.exists()


def process(tag, args, marks, output, reading, joint, original=None):
    path = HOME / tag
    only = "--pictures-only" in args
    argv = [sys.executable, "-m", "radial.fill_glyphs", *args, "--output", path]
    started = perf_counter()
    r = subprocess.run(argv, capture_output=True, timeout=180)
    clock = perf_counter() - started
    if r.returncode:
        raise RuntimeError((tag, r.returncode, r.stderr[-260:].decode(errors="replace")))
    record = read(path / "result.json")
    assert record == json.loads(r.stdout)
    assert record["replay"] == fill.RELEASE
    assert record["files"] == {p.name: sha(p) for p in path.iterdir() if p.name != "result.json"}
    assert (path / "ink.png").read_bytes() == marks and record["marks"] == len(fill.read_sheet(marks))
    if output is not None:
        assert record["visual"] == output.fingerprint
        same(output, path, None if only else joint, "answer")
    if original is not None:
        same(original, path, None if only else joint, "original")
    if only:
        assert "reading" not in record and not list(path.glob("*.eqg"))
    else:
        answer = reading.read(marks)
        assert record["reading"] == json.loads(json.dumps(app.speech(answer, 0.0)))
    return dict(
        seconds=clock,
        receipt=sha(path / "result.json"),
        files=record["files"],
        only=only,
        kind=record["kind"],
        marks=record["marks"],
        surface=record.get("visual"),
    )


def samples():
    found = re.findall(r'^\s*(history|verse|english): "([^"]+)"', Path(SCRIPT).read_text(), re.M)
    assert [a for a, _ in found] == ["history", "verse", "english"]
    for (id, text), truth in zip(found, ("篆", "晓少", "e"), strict=True):
        assert text.count("□") == len(truth)
        yield id, text, truth, [j for j, c in enumerate(text) if c == "□"]


def publish(tag, page, target, png_sheet, text, truth, reader):
    dest = OUT / tag
    dest.mkdir(parents=True, exist_ok=False)
    for name, cells in [("input", page), ("output", target)]:
        (dest / (name + ".png")).write_bytes(png(cells.canvas(columns=len(cells), side=32)))
        (dest / (name + ".html")).write_bytes(app.sheet(cells))
        assert unpack((dest / (name + ".html")).read_bytes()).strip_labels() == cells
    (dest / "ink.png").write_bytes(png_sheet)
    guesses = reader.read(png_sheet)
    return dict(
        input=text,
        reference=truth,
        reading=guesses.text,
        exact=guesses.text == truth,
        displayed=app.speech(guesses, 0.8)["name_if_available"],
        logp=guesses.logp,
        images={k.name: sha(k) for k in dest.iterdir()},
    )


def warm(net, reader, page, missing, expected):
    rows = []
    for _ in range(7):
        start = perf_counter()
        drawn = net.render(page, missing)
        source = drawn.apply(page)
        middle = perf_counter()
        readout = reader.read(drawn.marks)
        stop = perf_counter()
        assert drawn.marks == expected
        rows.append([middle - start, stop - middle, stop - start])
    return dict(
        raw=rows,
        median=[median(v) for v in zip(*rows, strict=True)],
        cells=len(source),
        marks=len(readout.scalar),
    )


def main(pin):
    started = perf_counter()
    root = cpu()
    if (
        not __debug__
        or sha(OUT / "protocol.md") != STUDY
        or sha(benchmark.OUT) != pin
        or sha(PAPER) != PAPER_SHA
    ):
        raise ValueError("Require the terminal receipts and original source")
    if HOME.exists() or RESULT.exists():
        raise FileExistsError(HOME)
    if (
        sha(benchmark.trial.FREEZE) != read(benchmark.OUT)["freeze"]
        or read(benchmark.trial.FREEZE)["bindings"]["replay"] != fill.RELEASE
    ):
        raise ValueError("Restoration and current CPU weights differ")
    weights, evidence = fill.receipt(fill.RELEASE)
    HOME.mkdir(parents=True)
    start = perf_counter()
    _, joint = lexicon()
    loaded = perf_counter()
    net = fill.Restorer.load()
    painted = perf_counter()
    reader = fill.Interpreter.load()
    finished = perf_counter()
    times = dict(alphabet=loaded - start, painter=painted - loaded, interpreter=finished - painted)
    entries = {}
    displays = {}
    repeated = {}
    h0 = None
    for tag, text, truth, sites in samples():
        page = joint.alphabet.spelling.render(text.encode()).strip_labels()
        output = net.render(page, sites)
        answer = output.apply(page)
        entries[tag] = process(
            tag, ["--text", text, "--marker", "□"], output.marks, answer, reader, joint
        )
        displays[tag] = publish(tag, page, answer, output.marks, text, truth, reader)
        repeated[tag] = warm(net, reader, page, sites, output.marks)
        if tag == "history":
            h0 = page, sites
        if tag == "verse":
            old_marks = output.marks
        print("Matched", tag, flush=True)
    page, holes = h0
    glyph = Glyph(23, 19, bytes(k % 256 for k in range(23 * 19 * 4)))
    assert joint.known(glyph) is None
    cells = list(page.cells)
    cells[0] = glyph
    opaque = Folio(tuple(cells))
    stem = HOME / "insert"
    app.encode(stem, opaque, joint)
    expected = net.render(opaque, holes)
    out = expected.apply(opaque)
    assert out.cells[0] == glyph
    pos = ["--holes", str(holes[0])]
    for tag, args in [
        ("frame", ["--frames", HOME / "insert-000.png", "--pictures-only"]),
        ("sheet", ["--stream", stem.with_suffix(".html"), "--pictures-only"]),
        ("code", ["--stream", stem.with_suffix(".eqg")]),
    ]:
        entries[tag] = process(tag, args + pos, expected.marks, out, reader, joint)
    cells[holes[0]] = Glyph(7, 9, bytes([125, 40, 240, 53]) * 63)
    altered = Folio(tuple(cells))
    app.encode(HOME / "new", altered, None)
    entries["changed"] = process(
        "changed",
        ["--frames", HOME / "new-000.png", "--pictures-only", *pos],
        expected.marks,
        out,
        reader,
        joint,
    )
    redraw = net.render(opaque, [], sites=range(len(opaque)))
    entries["redraw"] = process(
        "redraw",
        ["--stream", stem.with_suffix(".html")],
        redraw.marks,
        redraw.apply(opaque),
        reader,
        joint,
        opaque,
    )
    print("Verified alpha insert, erasure, redraw", flush=True)
    script = list(samples())[-1][1]
    example = Shaper()(script)
    start = script.index("□")
    place = example.locate(start, start + 1)
    assert place[1] - place[0] == 1
    render = net.render(example.cells, [place[0]])
    entries["composed"] = process(
        "composed",
        ["--text", script, "--composed", "--marker", "□"],
        render.marks,
        render.apply(example.cells),
        reader,
        joint,
    )
    entries["saved"] = process(
        "saved", ["--read-sheet", HOME / "verse" / "ink.png"], old_marks, None, reader, joint
    )
    saved = fill.page_of(old_marks).cells
    white = Glyph(16, 16, b"\xff" * 1024)
    changed = fill.as_sheet(Folio((white, saved[1])))
    mark = HOME / "blank.png"
    mark.write_bytes(changed)
    entries["white"] = process("white", ["--read-sheet", mark], changed, None, reader, joint)
    a, b = [reader.read(m) for m in (old_marks, changed)]
    assert a.scalar[1:] == b.scalar[1:] and a.logp[1:] == b.logp[1:]
    (OUT / "verse" / "intervention.png").write_bytes(changed)
    edited = dict(image=sha(mark), original=a.text, new=b.text, old_logp=a.logp, new_logp=b.logp)
    start = perf_counter()
    scan = OpenPrint.load()
    opened = perf_counter()
    extracted = scan.observe(PAPER.read_bytes()).view().visual.strip_labels()
    measured = perf_counter()
    output = net.render(extracted, [0])
    entries["scan"] = process(
        "scan", ["--scan", PAPER, "--holes", "0"], output.marks, output.apply(extracted), reader, joint
    )
    repeated["scan"] = warm(net, reader, extracted, [0], output.marks)
    report = dict(
        protocol=STUDY,
        replay=fill.RELEASE,
        restoration=pin,
        software={k: sha(k) for k in CODE},
        runs=entries,
        warm=repeated,
        examples=displays,
        load=times,
        edit=edited,
        physical=dict(
            mark=glyph.digest,
            inserted=opaque.fingerprint,
            altered=altered.fingerprint,
            first_redrawn=fill.page_of(redraw.marks).cells[0].digest,
        ),
        assets=dict(
            sensor=sensor.CAMERA.stat().st_size,
            page=weights.stat().st_size,
            parameters=evidence["sizes"],
        ),
        image=dict(
            width=len(extracted),
            surface=extracted.fingerprint,
            raw=PAPER_SHA,
            load=opened - start,
            extract=measured - opened,
        ),
        cost=receipt(root, started),
    )
    assert report["cost"]["seconds"] < 1200 and report["cost"]["swap_bytes"] == 0
    write(RESULT, report)
    print("Page CLI", len(entries), sha(RESULT), report["cost"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
