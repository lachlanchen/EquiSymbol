"""Exercise live automatic routing in mixed questions, packets and fresh processes."""

from __future__ import annotations
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import json
import sys
import subprocess

from PIL import Image
from radial import stream_sign_sensor as sensor
from radial.stream_ink_crossings import Capture
from radial.stream_folio import Glyph, Folio, png
from radial.stream_selection_base import lexicon
from research import check_stream_spliced_input as original
from research import grade_stream_ink_crossings as trial
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

OLD = "429dc16152cafb6c0cecd40841864cde0bfb2002f5c327ed8b487c115e90cbf4"
SCRIPT = "research/check_stream_resolution_turns.py"
FILES = (*original.CODE, SCRIPT, "radial/stream_ink_crossings.py", "radial/stream_sign_sensor.py")
panel = trial.panel
sign = panel.sign
OUT = panel.PUB / "turns.json"
DATA = panel.HERE / "turns.jsonl.gz"


def previous():
    for idx, a, b in islice(sign.illustrated(), 8):
        yield "one", idx, [png(a)], ["这个字", "是怎样演变的？"]
        yield "two", idx, [png(a), png(b)], ["How did ", " change into ", "?"]
        yield "joined", idx, [png(sign.joint(a, b))], ["这两种写法", "有什么联系？"]
    for name, source in [
        ("paragraph", sign.paragraphs()),
        ("book", (r for _, r in original.reference.book.pictures(original.reference.BOOK))),
    ]:
        for i, raw in enumerate(islice(source, 4)):
            yield name, i, [raw], ["阅读", "后用英文概括。"]


def singletons():
    rows = read(panel.HERE / "new.json")
    with ZipFile(panel.HERE / "inputs.zip") as z:
        for r in rows:
            if r["kind"] == "independent" and r["index"] == 0 and r["view"] in ("first", "vertical"):
                b = z.read(r["file"])
                assert sign.h(b) == r["png"]
                yield (
                    r["group"] + "-" + r["view"],
                    r["index"],
                    [b],
                    ["Look at ", ". What does this shape mean?"],
                )


def command(reader, raw):
    begin = perf_counter()
    with TemporaryDirectory(dir=panel.HERE) as d:
        path = Path(d) / "photo.png"
        out = Path(d) / "view"
        path.write_bytes(raw)
        start = perf_counter()
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "radial.see_glyphs",
                "--text",
                "读",
                "--image",
                str(path),
                "--text",
                "?",
                "--output",
                str(out),
                "--packet",
                "--individual",
            ],
            stdout=subprocess.PIPE,
            check=True,
            timeout=90,
        )
        elapsed = perf_counter() - start
        manifest = read(out / "index.json")
        expected = reader.inspect("读", raw, "?")
        assert manifest["visual"] == expected.visual.fingerprint
        assert json.loads(result.stdout) == {k: manifest[k] for k in ("cells", "visual", "files")}
        assert manifest["files"] == {
            str(n.name): sha(n) for n in out.iterdir() if n.name != "index.json"
        }
        assert expected.visual == Folio.join([f.read_bytes() for f in sorted(out.glob("input-*.png"))])
        assert expected.visual == reader.unpack((out / "input.html").read_bytes())
        assert expected.visual == reader.unpack((out / "input.eqg").read_bytes())
        assert json.loads(json.dumps(expected.index)) == manifest["parts"]
        for j, c in enumerate(expected.visual.cells):
            with Image.open(out / f"glyph-{j:04}.png") as im:
                assert c == Glyph.from_image(im)
        m = manifest["parts"][1]
        return dict(
            seconds=elapsed,
            seconds_with_check=perf_counter() - begin,
            cells=len(expected.visual),
            source=sign.h(raw),
            visual=expected.visual.fingerprint,
            manifest=sha(out / "index.json"),
            action=m["mode"],
            veto=m["whole_veto"],
            crossings=m["whole_crossings"],
        )


def main(pin):
    started = perf_counter()
    cg = cpu()
    assert pin == sensor.DECISION == sha(trial.OUT) and read(trial.OUT)["eligible"]
    assert not OUT.exists() and not DATA.exists()
    assert sha(original.OUT) == OLD
    prior = read(original.OUT)
    entries = list(load_rows(original.DATA, prior["rows"]))
    code = {p: sha(p) for p in FILES}
    _, joint = lexicon()
    nb = original.desk.Notebook(joint)
    engine = nb.splicer.layer
    assert isinstance(engine, Capture)
    controls = []
    rows = []
    for source, pre in zip(previous(), entries, strict=True):
        group, i, photos, _ = source
        assert pre["sources"] == list(map(sign.h, photos))
        assert (group, i) == (pre["group"], pre["index"])
        if not controls:
            controls.append(command(engine, photos[0]))
        rows.append(original.inspect(*source, nb))
    previous_results = original.summary(rows)
    for src in singletons():
        rows.append(original.inspect(*src, nb))
    rejections = {}
    for r in load_rows(trial.DATA, read(trial.OUT)["ledger"]):
        if r["group"] == "paragraph" and r["gates"]["layout"] and not r["gates"]["current"]:
            rejections[r["index"]] = r["png"]
    for i, raw in enumerate(sign.paragraphs()):
        if i in rejections:
            assert rejections[i] == sign.h(raw)
            rows.append(original.inspect("veto", i, [raw], ["读", "。"], nb))
            if len(controls) == 1:
                controls.append(command(engine, raw))
    assert len(rows) == 43 and len(rejections) == 5 and len(entries) == 32
    ok = sum(x["confirmed"] for x in rows)
    assert len(controls) == 2 and controls[1]["veto"]
    assert code == {k: sha(k) for k in code}
    ledger = save_rows(DATA, rows)
    assert original.summary(load_rows(DATA, ledger)) == original.summary(rows)
    cost = receipt(cg, started)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        OUT,
        dict(
            decision=pin,
            earlier=OLD,
            files=code,
            former=prior["stats"],
            current=previous_results,
            all=original.summary(rows),
            verified=ok,
            n=len(rows),
            commands=controls,
            errors=[
                dict(group=x["group"], index=x["index"], issues=x["issues"])
                for x in rows
                if not x["confirmed"]
            ],
            ledger=ledger,
            cost=cost,
        ),
    )
    print(sha(OUT), ok, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
