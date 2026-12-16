"""Verify the combined research build at desktop and phone widths."""

from pathlib import Path
import sys
from time import perf_counter

import torch

from research.glyph_law.inputs import bounds, receipt
from research.stream_exam_kit import load_rows
from research.stream_legend import read, write, sha
from . import collect as c, score, screens

REPORT = c.PUBLIC / "interface.json"
VIEWS = c.LOCAL / "screens"


def run(freeze_pin, score_pin):
    started = perf_counter()
    torch.set_num_threads(1)
    budget = bounds(8, False)
    if REPORT.exists():
        raise FileExistsError("Combined build already checked")
    frozen, prior, _ = score.reload(freeze_pin)
    assert sha(score.RESULT) == score_pin
    result = read(score.RESULT)
    assert result["freeze"] == freeze_pin and result["scorer"] == sha(Path(score.__file__))
    assert result["checked"]["provenance_errors"] == 0
    rows = list(load_rows(score.GRADE, result["grade"]))
    assert len(rows) == 32 and result["total"] == score.summarize(rows)
    assert result["eligible"] == prior["accepted"]
    package = c.package(prior["package"]["html_sha256"])
    assert package == frozen["package"]
    files = [c.HERE / f for f in ("interface.py", "connection.py", "screens.py")] + [screens.MARK]
    bound = {str(p): sha(p) for p in files}
    check = screens.check(
        c.STANDALONE, package["provenance"], c.WEB, c.verify.BROWSER, c.assets.ATLAS, VIEWS
    )
    assert sha(c.WEB) == package["web"]["sha"] and sha(c.STANDALONE) == package["standalone"]["sha"]
    assert bound == {str(p): sha(p) for p in files}
    assert all(s["inserted"] == check["views"]["en"]["inserted"] for s in check["views"].values())
    assert result["total"]["n"] == 32 and sha(c.FREEZE) == freeze_pin and sha(score.RESULT) == score_pin
    cost = receipt(budget, started)
    assert not cost["swap_bytes"] and cost["seconds"] < 3600
    write(
        REPORT,
        dict(
            freeze=freeze_pin,
            result=score_pin,
            bindings=bound,
            checks=check,
            web=package["web"],
            offline=package["standalone"],
            passed=True,
            optional_research_release=prior["accepted"],
            cost=cost,
        ),
    )
    print("terminal", sha(REPORT), prior["accepted"])


if __name__ == "__main__":
    run(*sys.argv[1:])
