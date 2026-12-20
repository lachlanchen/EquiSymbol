"""Repeat the original photographs, then reuse the actual returned stream."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import torch
from research.visual_dialogue import common as c, desk
from research.open_inscription.browser import CASES, check_case
from equisymbol import atlas_reader as app
from equisymbol.visual_dialogue import open_forms
from . import choose as d


def run(result, prev):
    start = c.start()
    assert prev == d.BROWSER
    old_path = d.original.E / "browser.json"
    history = c.read(old_path, prev)
    edition = app.atlas.EDITION
    outcome = c.read(d.E / "result.json", result)
    bindings = {
        **open_forms.FILES,
        **c.pins(
            [
                d.E / "result.json",
                d.E / "protocol.md",
                old_path,
                "equisymbol/atlas_reader.py",
                "research/open_inscription/browser.py",
                c.M / "anchors.py",
                "equisymbol/open_inscription.py",
                "equisymbol/visual_reader.py",
                d.R / "browser.py",
                "research/visual_focus/application.py",
                "research/visual_dialogue/desk.py",
                "research/visual_dialogue/interact.py",
                *(
                    c.M / f
                    for f in (
                        "focus.py",
                        "workspace.py",
                        "web.py",
                        "studio/index.html",
                        "studio/style.css",
                        "studio/app.js",
                    )
                ),
            ]
        ),
    }
    dest = d.E / "examples"
    receipt = d.E / "browser.json"
    if dest.exists() or receipt.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=d.E) as tmp:
        folder = Path(tmp) / "public"
        folder.mkdir()
        begun = perf_counter()
        with app.reader("0", result, experimental=True) as (model, reader):
            loaded = perf_counter() - begun
            with desk.open_tab(model, folder, reader) as tab:
                cases = []
                for case, before in zip(CASES, history["examples"], strict=True):
                    row = check_case(tab, reader, folder, *case)
                    for key in (
                        "submitted",
                        "name",
                        "heading",
                        "lang",
                        "question",
                    ):
                        assert before[key] == row[key]
                    assert list(row["expected"]) == before["expected"]
                    row["previous_correct"] = before["correct"]
                    row["reused"] = None
                    if row["returned"]:
                        emitted = (folder / case[0] / "answer.eqg").read_bytes()
                        assert emitted == tab.fetch("getMarks")
                        tab.tap("answerSource")
                        assert tab.fetch("getPage") == emitted
                        row["reused"] = c.digest(emitted)
                    print(
                        "browser",
                        row["name"],
                        row["actual"]["proposed"],
                        row["fields"],
                        row["correct"],
                        flush=True,
                    )
                    cases.append(row)
                shots = tab.screens
            assert not tab.errors
            archive = {
                str(f.relative_to(folder)): c.sha(f)
                for f in folder.rglob("*")
                if f.is_file()
            }
            peak = torch.cuda.max_memory_allocated()
            assert peak <= 19 * 1024**3
            about = reader.about
            assert outcome["accepted"] == about["focus"]["recommended"]
        c.verify(bindings)
        folder.rename(dest)
    doc = dict(
        bindings=bindings,
        score=result,
        release=edition,
        examples=cases,
        screens=shots,
        files=archive,
        reader=about,
        switched=cases[0]["returned"] != cases[1]["returned"],
        load_s=loaded,
        peak=peak,
        cost=c.cost(start),
    )
    print("browser seal", c.save(receipt, doc), len(archive), doc["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
