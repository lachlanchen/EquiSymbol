"""Check private browser captures of the first held leaf against original ink."""

from __future__ import annotations
from base64 import b64decode
import sys
from time import perf_counter
from math import isclose
from PIL import Image
from research.check_stream_facsimile_desk import (
    Joint,
    Alphabet,
    Spellings,
    StreamCodec,
    Tiles,
    STUDIO,
    loads,
    sha,
    read,
    write,
)
from research.emit_stream_inline import cpu, receipt
from research.benchmark_stream_page_memory import PUB, check
from research.replay_stream_page_writer import PRIVATE
from radial.stream_codec import END, V
from radial.stream_folio import Glyph, png
from radial.stream_page_writer import typed
from radial.stream_portable_ink import load

PROFILE = ".local/stream-v1/handwriting/recognition/path/camera/reader.json"
READER = "2304d140673781937e708c10c8320092fc4768db03abb3fcb01ef4e1ce842f36"

FILES = (
    "radial/stream_page_desk.py",
    "radial/stream_desk.py",
    "radial/desk/pages.js",
    "radial/desk/pages.css",
    "radial/desk/pages.html",
    "radial/desk/desk.js",
    "radial/desk/index.html",
    "radial/stream_page_memory.py",
    "radial/stream_page_writer.py",
)


def decoded(x):
    return b64decode(x, validate=True)


def verify(run, prior, j):
    assert (run / "ok").read_text().strip() == "success"

    def data(task):
        return read(run / (task + ".json"))

    def unpack(packet):
        x = j.read(loads(decoded(packet["eqg"]), j))
        assert not any(any(e) for e in x.errors) and packet["fingerprint"] == x.cells.fingerprint
        assert len(x.cells) == packet["cells"]
        return x.cells

    sample = prior["default_sample"]
    for name, pin in sample["files"].items():
        assert sha(PRIVATE / (name + ".png")) == pin
    layout = data("layout")
    reimport = data("layout_import")
    page = unpack(layout["page"])
    assert page.fingerprint == unpack(reimport["page"]).fingerprint
    assert layout["memory"] == reimport["memory"] and layout["memory"]
    assert decoded(layout["page"]["eqg"]) == (run / "page.eqg").read_bytes()
    assert not reimport["boxes"]
    original = Image.open(PRIVATE / "sheet.png")
    reference = Glyph.from_image(Image.open(PRIVATE / "symbol.png"))
    assert tuple(layout["size"]) == original.size
    for i, (box, cell) in enumerate(zip(layout["boxes"], page.cells, strict=True)):
        assert box["index"] == i and Glyph.from_image(original.crop(box["rect"])).digest == cell.digest
    first = data("before")
    pos = first["match"]["strongest"]
    assert data("trace") == first["trace"] and prior["measurements"]["direct"]["pages"][0]["cases"][0][
        "raw"
    ] == sha(run / "answer.eqg")
    for packet, file in ((first["question"], "question.eqg"), (first["output"], "answer.eqg")):
        assert decoded(packet["eqg"]) == (run / file).read_bytes()
    assert (run / "original.png").read_bytes() == decoded(first["originals"][0])
    capture = load(PROFILE, READER)
    raw = (run / "answer.eqv").read_bytes()
    z, _ = capture.inspect(raw)
    assert not z.changed and raw == z.to_bytes() == decoded(first["output"]["features"]["wires"]["0"])
    assert z.glyph.digest == page.cells[pos - 1].digest
    assert capture.convey(unpack(first["output"])).at(0) == raw
    assert unpack(data("peek")).fingerprint == unpack(first["question"]).fingerprint
    suffix = Glyph.from_image(Image.open(run / "original.png"))
    counts = {}
    for k in (
        "before",
        "edit",
        "undo",
        "direct",
        "match",
        "after",
        "repeat",
        "typed",
        "field",
        "import",
    ):
        x = data(k)
        trace = x["trace"]
        assert x["page"] == page.fingerprint and trace["page_size"] == len(page)
        assert x["reused"] == (k != "direct") and trace["edited"] == (k == "edit")
        query = unpack(x["question"])
        cue = unpack(x["cue"]).cells[0]
        assert (
            cue.digest
            == {"repeat": page.cells[pos], "typed": typed(j, "國"), "field": suffix}.get(
                k, reference
            ).digest
        )
        assert [c.digest for c in query.cells if j.known(c) is None] == [cue.digest]
        got = unpack(x["output"])
        assert len(got) == 1 and len(x["positions"]) == 1
        place = x["positions"][0][0]
        if k != "typed":
            assert place == pos + {"match": 0, "edit": 0, "after": 1, "repeat": 1, "field": 0}.get(k, -1)
        assert got.cells[0].digest == page.cells[place].digest
        assert decoded(x["originals"][0]) == png(got.cells[0].original())
        assert x["positions"] == trace["page_positions"]
        assert trace["output"]["stop"] == "eos" and trace["output"]["carrier"] == got.fingerprint
        chosen = trace["prompt"][trace["occurrences"][place]]
        assert chosen >= V and trace["output"]["actions"] == [chosen, END]
        assert trace["output"]["actions"] == [step["action"] for step in trace["steps"]]
        for step in trace["steps"]:
            assert len(step["conditional"]) == len(page) + 1
            assert isclose(sum(step["conditional"]), 1.0, abs_tol=2e-5)
        if k in ("undo", "import", "direct"):
            assert (
                x["output"]["eqg"] == first["output"]["eqg"]
                and x["question"]["eqg"] == first["question"]["eqg"]
            )
        counts[k] = dict(
            position=place,
            match=x["match"]["strongest"],
            stop=trace["output"]["stop"],
            seconds=x["seconds"],
            model=x["model_seconds"],
            pixels=got.cells[0].digest,
            reuse=x["reused"],
        )
    for name in ("first", "small", "intercept", "compact"):
        with Image.open(run / (name + ".png")) as pic:
            pic.verify()
    return dict(
        cells=len(page),
        page=page.fingerprint,
        layout_seconds=layout["seconds"],
        bytes=len(decoded(layout["memory"])),
        observations=counts,
        files={p.name: sha(p) for p in sorted(run.iterdir()) if p.is_file()},
    )


def run(folder, pin):
    start = perf_counter()
    cg = cpu()
    target = PUB / "browser.json"
    assert __debug__ and not target.exists() and pin == sha(PUB / "timings.json")
    rec = read(PUB / "timings.json")
    assert rec["result"]["eligible"] and sha(FILES[7]) == rec["source"]
    prior = check(rec["inputs"])
    j = Joint(
        Alphabet.native(Spellings(Tiles.load()), StreamCodec.load("models/glyph-stream/bytes.json"))
    )
    results = verify(STUDIO / folder, prior, j)
    write(
        target,
        dict(
            reader=READER,
            timings=pin,
            result=results,
            code={p: sha(p) for p in FILES},
            replay=sha(__file__),
            cost=receipt(cg, start),
        ),
    )
    print(sha(target), results["cells"], len(results["observations"]))


if __name__ == "__main__":
    run(*sys.argv[1:])
