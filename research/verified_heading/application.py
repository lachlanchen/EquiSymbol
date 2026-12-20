"""Repeat the fixed interface checks with verification reached from each input."""

from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path
import sys

import torch
from equisymbol import visual_reader
from equisymbol.visual_dialogue import verified
from research.visual_dialogue import common as c, desk
from research.visual_focus.application import ASKS, native, in_browser
from . import choose as d, grade

DEST = d.W / "application"
OUTPUT = d.E / "application.json"


def run(edition, score):
    start = c.start()
    assert not DEST.exists()
    assert score == verified.DECISION
    c.check(visual_reader.RECEIPT, edition)
    results = c.read(grade.RESULT, score)
    tx = visual_reader.Edition.checked()
    files = c.pins(
        [
            d.R / "application.py",
            d.E / "protocol.md",
            c.M / "verified.py",
            c.M / "verify_name.py",
            "research/visual_focus/application.py",
            c.M / "focus.py",
            c.M / "subject.py",
            c.M / "workspace.py",
            c.M / "web.py",
            c.M / "studio/app.js",
            c.M / "studio/index.html",
            c.M / "studio/style.css",
            "equisymbol/visual_reader.py",
            visual_reader.RECEIPT,
            grade.RESULT,
        ]
    )
    with TemporaryDirectory(dir=d.W) as parent, visual_reader.open_reader(
        "0", books=True, edition=tx
    ) as (model, books):
        work = Path(parent) / "output"
        reader = verified.Verified.load(books)
        rows = native(reader, work)
        print(
            "input comparisons", [(k, r["same"]) for k, r in rows.items()], flush=True
        )
        (work / "desk").mkdir()
        browser = {}
        with desk.open_tab(model, work / "desk", reader) as tab:
            for i, channel in ((0, "text"), (1, "camera"), (2, "camera")):
                name, _, text, _ = ASKS[i]
                output = in_browser(tab, name, text, channel)
                output.update(
                    same=output["actual"] == rows[name]["inputs"][channel]["actual"]
                )
                if output["actual"]["answer"]:
                    tab.tap("answerSource")
                    output["transfer"] = c.digest(tab.fetch("getPage"))
                    assert output["transfer"] == output["actual"]["answer"]
                browser[name] = output
            screens = tab.screens
        assert not tab.errors
        peak = torch.cuda.max_memory_allocated()
        assert peak <= 19 * 1024**3
        status = Counter(
            v["actual"]["status"] for r in rows.values() for v in r["inputs"].values()
        )
        c.verify(files)
        work.rename(DEST)
    record = dict(
        bindings=files,
        rows=rows,
        browser=browser,
        screens=screens,
        peak=peak,
        recommended=results["accepted"],
        statuses=status,
        cost=c.cost(start),
    )
    print("sealed", c.save(OUTPUT, record), status, record["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
