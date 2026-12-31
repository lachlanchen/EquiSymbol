"""Bind the two live views and retain a short physical example from the public note."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
from subprocess import check_output
import sys

from PIL import Image
from equisymbol.paired_stream import PairedStrip
from equisymbol.visual_dialogue.print_run import proof
from radial.stream_folio import png
from research.visual_desk.nhc import checked, sha
from research.visual_desk.browser import ROOT
from . import base as b
from .example import EX, setup


def compare(strip):
    picture, boxes = proof(strip)
    raw = png(picture)
    with Image.open(BytesIO(raw)) as img:
        assert all(
            img.crop(bounds).tobytes() == glyph.rgba
            for glyph, bounds in zip(strip.cells, boxes, strict=True)
        )
    return raw


def main(pin, attempt, reader, old):
    b.cpu()
    assert (
        attempt.isalnum() and reader.isalnum() and len(old) == 40 and int(old, 16) > 0
    )
    seen = b.WORK / attempt
    packet = checked(seen / "browser.json", pin)
    screens = json.loads(packet)
    assert screens["passed"] and all(
        sha(Path(p)) == h for p, h in screens["programs"].items()
    )
    trial = json.loads(checked(b.OUT / "example.json", screens["example"]))
    assert trial["program"] == sha(Path("research/paired_stream/example.py"))
    result = json.loads(checked(b.OUT / "comparison.json", trial["comparison"]))
    replay = json.loads(checked(b.OUT / "replay.json", result["replay"]))
    assert all(replay[k] == v for k, v in b.bindings().items())
    assert all(
        sha(check_output(["git", "show", old + ":" + k])) == v
        for k, v in replay["original_inputs"].items()
    )
    verified = json.loads(checked(b.OUT / "records.json", result["records"]))
    assert len(verified["items"]) == 26 and len(verified["reports"]) == 13
    for kind, record in result["table"].items():
        items = [r["runs"][kind] for r in verified["items"]]
        assert all(
            q == sum(t.get(k, False) for t in items)
            for k, q in record.items()
            if k not in ("both", "errors")
        )
    for mode, summary in screens["observed"].items():
        for oldq, app in zip(trial["trials"][:2], summary["comparisons"], strict=True):
            assert oldq["state"] == oldq["paired"] == app["state"]
            assert all(
                (oldq["answer"], oldq["image"])
                == (app[k]["answer"], app[k]["answer_png"])
                for k in ("picture", "paired")
            )
        assert summary["followup"]["answer"] == trial["trials"][3]["answer"]
        assert summary["modified"]["answer"] == trial["raw"]["answer"]
        assert summary["rejected"] and summary["offline"]["offline"]
    case, _, _ = setup()
    photo = ROOT / reader / "again"
    original = case["reentry"]
    page = PairedStrip.loads(checked(EX / "page.eqr", trial["inputs"][0]["sha"]))
    sample = page.select(0, 18)
    pieces = {
        "browser.json": packet,
        "example/crops.png": compare(sample.original),
        "example/proposal.png": compare(sample.reading),
        "example/raw-control.png": checked(
            photo / "answer.png", original["answer_png"]
        ),
        "example/raw-control.eqg": checked(photo / "answer.eqg", original["answer"]),
    }
    assert original["answer"] == trial["raw"]["answer"]
    assert set(screens["observed"]) == {"desktop", "phone"}
    for dev, stats in screens["observed"].items():
        pieces["example/" + dev + ".png"] = checked(
            seen / dev / "reopened.png", stats["screen"]
        )
        pieces["example/" + dev + "-follow.png"] = checked(
            seen / dev / "follow.png", stats["followup_screen"]
        )
    for f, data in pieces.items():
        with (b.OUT / f).open("xb") as out:
            out.write(data)
    listed = sorted([*pieces, *("example/" + e["file"] for e in trial["inputs"])])
    assert all(sha(b.OUT / k) == sha(v) for k, v in pieces.items())
    b.close(
        "release",
        dict(
            program=sha(Path(__file__)),
            example=screens["example"],
            browser=pin,
            comparison=trial["comparison"],
            verified=True,
            eligible=bool(result["equal"] and trial["passed"]),
            previous_checkout=old,
            files={k: sha(b.OUT / k) for k in listed},
            selection=[0, 18],
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
