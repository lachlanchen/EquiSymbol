"""Replay the ordinary CLI on the six prespecified public examples."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import subprocess
import sys
import shutil
import json
import torch
from PIL import Image
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.answer_ink import Reader
from research.visual_dialogue import common as c


def replay(learner, src, dst):
    old = c.read(src / "reply.json")
    x = c.check(src / "answer.eqg", old["files"]["answer.eqg"])
    assert old["answer"]["valid"] and old["stop"] in c.STOP
    seq = Carrier.receive(lexicon(), x.read_bytes())
    assert old["answer"]["visible"] == seq.ink.fingerprint
    assert not seq.unidentified and "".join(seq.characters) == old["text"]
    tic = perf_counter()
    data = subprocess.check_output(
        [sys.executable, "-m", "equisymbol.short_answer", str(x), "--out", str(dst)],
        timeout=35,
    )
    took = perf_counter() - tic
    y = json.loads(data)
    assert y == c.read(dst / "selection.json")
    assert y["source"] == seq.ink.fingerprint
    result = Carrier.receive(lexicon(), (dst / "answer.eqg").read_bytes())
    assert y["output"] == result.ink.fingerprint and not result.unidentified
    u, v = y["start"], y["stop"]
    assert 0 <= u < v <= len(seq.ink)
    assert seq.ink.cells[u:v] == result.ink.cells
    assert "".join(result.characters) == y["text"] == old["text"][u:v]
    actual = learner.select(seq.ink)
    assert (actual.start, actual.stop, actual.mass) == (u, v, y["mass"])
    assert actual.glyphs.cells == result.ink.cells
    with Image.open(dst / "answer.png") as png:
        preview = result.ink.canvas(columns=min(32, v - u))
        assert png.mode == preview.mode and png.size == preview.size
        assert png.tobytes() == preview.tobytes()
    return dict(
        example=src.parent.name,
        input=src.name,
        stop=old["stop"],
        original=c.pins([x, src / "reply.json", src / "answer.png"]),
        files={p.name: c.sha(p) for p in sorted(dst.iterdir())},
        choice=y,
        source_cells=len(seq.ink),
        cli_wall_s=took,
    )


def run(fit, protocol, output):
    tic = c.timeline()
    torch.set_num_threads(1)
    root = c.BASE / "visible-answer"
    dest = Path(output)
    if dest.exists():
        raise FileExistsError(dest)
    c.check(root / "controls.md", protocol)
    manifest = Path("models/glyph-stream/visible-answer/fit.json")
    model = Reader.load(expected=fit)
    binds = c.pins(
        [
            manifest,
            root / "controls.md",
            "research/visible_answer/examples.py",
            "equisymbol/short_answer.py",
            "equisymbol/answer_ink.py",
            "equisymbol/visible_reply.py",
            "radial/stream_folio.py",
            "radial/ilm/tokens.py",
            "models/glyph-stream/bytes.json",
            "models/glyph-stream/tiles/manifest.json",
            "models/glyph-stream/tiles/palette.bin",
        ]
    )
    samples = c.BASE / "print-reading/single"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp) / "sample"
        cases = [
            replay(model, samples / i / mode, work / i / mode)
            for i in ("1", "2")
            for mode in ("typed", "altered-photo", "altered-choice")
        ]
        c.verify(binds)
        receipt = c.save(
            work / "replay.json", dict(bindings=binds, cases=cases, cost=c.cost(tic))
        )
        shutil.move(str(work), str(dest))
    print(receipt)


if __name__ == "__main__":
    run(*sys.argv[1:])
