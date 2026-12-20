"""Repeat six character questions on the open edition and retain every reply."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import torch

from equisymbol import open_inscription as app
from equisymbol.visual_dialogue import open_forms
from research.inline_glyphs import visit
from research.visual_dialogue import common as c, desk, interact
from . import choose as d


def public(run, folder, record):
    key = record["name"]
    data = (folder / (key + ".zip")).read_bytes()
    assert c.digest(data) == record["file"]
    doc, files = interact.unpack(data)
    assert doc["reader"]["shelf"] == open_forms.FILES[str(open_forms.CATALOG)]
    assert {k: c.digest(x) for k, x in files.items()} == doc["files"]
    dest = folder / key
    dest.mkdir()
    for k, b in files.items():
        p = Path(k)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError("Unexpected member")
        if k in (
            "question/image.png",
            "entry.png",
            "answer.png",
            "answer.eqg",
            "title.png",
        ) or k.startswith("runs/"):
            (dest / p).parent.mkdir(exist_ok=True)
            (dest / p).write_bytes(b)
    record["segments"] = doc.get("segments", [])
    prev = next(r for r in run["examples"] if r["name"] == key)
    assert record["request"] == prev["request"] and record["kind"] == prev["kind"]
    record["same_as_private"] = record.get("answer") is not None and record.get(
        "answer"
    ) == prev.get("answer")


def run(plan, edition, prior):
    clock = c.start()
    assert app.EDITION == edition
    c.check(d.E / "mixed.md", plan)
    c.check(app.ROOT / "evidence/stream-v1/visual-dialogue/reader.json", edition)
    parent = c.read(visit.RECEIPT, prior)
    out = d.E / "mixed.json"
    pub = d.E / "mixed"
    if out.exists() or pub.exists():
        raise FileExistsError(out)
    files = {
        **open_forms.FILES,
        **c.pins(
            [
                d.E / "mixed.md",
                d.ROOT / "mixed.py",
                "equisymbol/open_inscription.py",
                "research/inline_glyphs/visit.py",
                "research/visual_dialogue/desk.py",
                "research/visual_dialogue/interact.py",
                visit.RECEIPT,
                *(
                    c.M / k
                    for k in (
                        "open_forms.py",
                        "inline.py",
                        "inline_reading.py",
                        "reference.py",
                        "web.py",
                        "studio/app.js",
                        "studio/index.html",
                        "studio/style.css",
                    )
                ),
            ]
        ),
    }
    c.verify(files)
    with TemporaryDirectory(dir=d.E) as tmp:
        folder = Path(tmp) / "open"
        folder.mkdir()
        start = perf_counter()
        with app.open_atlas("0", mixed=True) as (model, reader):
            loaded = perf_counter() - start
            assert reader.about["inline"] == parent["reader"]["inline"]
            rows = []
            with desk.open_tab(model, folder, reader) as tab:
                for args in visit.CASES[:6]:
                    result = visit.read(tab, reader.book, *args)
                    public(parent, folder, result)
                    print(
                        "illustrations",
                        args[0],
                        result["fields"],
                        result.get("transcripts"),
                        result["stop"],
                        flush=True,
                    )
                    rows.append(result)
                pics = tab.screens
            assert not tab.errors and len(pics) == len(rows) == 6
            peak = torch.cuda.max_memory_allocated()
            assert peak <= 19 * 1024**3
            info = reader.about
        c.verify(files)
        saved = {
            str(f.relative_to(folder)): c.sha(f)
            for f in folder.rglob("*")
            if f.is_file()
        }
        folder.rename(pub)
    record = dict(
        bindings=files,
        edition=edition,
        plan=plan,
        prior=prior,
        reader=info,
        load_s=loaded,
        peak=peak,
        files=saved,
        screens=pics,
        rows=rows,
        cost=c.cost(clock),
    )
    print("mixed", c.save(out, record), record["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
