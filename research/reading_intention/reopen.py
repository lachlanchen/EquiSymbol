"""Run a single fresh public entry point against an authenticated interactive answer."""

from base64 import b64decode
import json
import sys

import cv2
import torch

from equisymbol import character_history as product
from equisymbol.visual_dialogue import reading
from .visit import RESULT, TARGET, examples, c, d


def run(receipt):
    begin = c.start()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    dest = d.E / "single.json"
    folder = d.W / "entry"
    mode = c.read(RESULT, receipt)
    if not mode["approved"] or receipt != product.BROWSER:
        raise ValueError("Only the approved reader can be opened")
    if folder.exists() or dest.exists():
        raise FileExistsError(folder)
    checks = c.read(
        TARGET / "explicit/checks.json", mode["operations"]["explicit"]["ledger"]
    )
    first = checks["rows"][0]
    wire = (TARGET / "explicit/case-00-0.jsonl").read_bytes()
    assert c.digest(wire) == first["wire"] and first["exact"]
    drawing = json.loads(wire.splitlines()[-1])["drawing"]
    expected = b64decode(drawing["answer"]["value"], validate=True)
    code = c.pins([d.R / "reopen.py", "equisymbol/character_history.py", RESULT])
    product.main(
        [
            "--device",
            "0",
            "--text",
            examples.request(examples.TITLES[0], False),
            "--out",
            str(folder),
        ]
    )
    rec = json.loads((folder / "record.json").read_bytes())
    assert (
        rec["status"] == "opened"
        and rec["title"] == drawing["title"] == examples.TITLES[0]
    )
    assert rec["stop"] == drawing["stop"] == "stop"
    for k, pin in rec["files"].items():
        assert c.sha(folder / k) == pin
    actual = (folder / "answer.eqg").read_bytes()
    assert actual == expected
    cells = reading.opaque(actual).cells
    assert len(cells) == len(rec["rows"]) == len(drawing["forms"])
    for r, g in zip(rec["rows"], cells, strict=True):
        assert r["glyph"] == g.digest
    c.verify(code)
    gpu = torch.cuda.max_memory_allocated()
    assert gpu < 19 * (1 << 30)
    out = dict(
        browser=receipt,
        bindings=code,
        cells=len(cells),
        record=c.sha(folder / "record.json"),
        stream=c.digest(actual),
        matched=True,
        wire=first["wire"],
        peak=gpu,
        cost=c.cost(begin),
    )
    print("reopened", c.save(dest, out), len(cells), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
