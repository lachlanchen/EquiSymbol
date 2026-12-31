"""Hold answers and address keys outside inference on unreformatted report pages."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
import os
import json
import sys
import torch

from equisymbol.glyphs import Reader, PDFPage
from equisymbol.day import workbook
from .browser import information, pictured
from .nhc import PUBLIC, ROOT, sha, checked, dump
from .nhc_panel import sources, DOCUMENTS, VIEWS

PANEL = "07e9009ef5a09e89aef8198d9d0bb24d4c559511266a529403fde2cdfbc7f22f"
RUN = ROOT / "answers"
DEPENDS = [
    PUBLIC / "reports.md",
    PUBLIC / "questions.json",
    PUBLIC / "documents.json",
    Path(__file__),
    Path("research/visual_desk/nhc_panel.py"),
    Path("research/visual_desk/nhc.py"),
    Path("research/visual_desk/browser.py"),
    Path("equisymbol/day/workbook.py"),
    Path("equisymbol/glyphs.py"),
    Path("equisymbol/day/ask.py"),
    Path("equisymbol/page_packets.py"),
    Path("equisymbol/visible_pdf.py"),
    Path("equisymbol/follow_page.py"),
]


def check_panel():
    panel = json.loads(checked(PUBLIC / "questions.json", PANEL))
    assert panel["documents"] == DOCUMENTS and tuple(panel["views"]) == VIEWS
    assert sha(Path("research/visual_desk/nhc_panel.py")) == panel["program"]
    path = Path("research/visual_desk/browser.py")
    now = path.read_bytes()
    if sha(now) != panel["typesetter"]:
        # Chromium streaming required a change to the Probe class. The original
        # seal covers the whole file. Verify the original, then compare every
        # byte up to the browser harness and every saved question image.
        from subprocess import check_output
        old = "e1912a5e20fdf2d889a05174a59c52e24484f53d"
        prior = check_output(["git", "show", old + ":" + str(path)])
        assert sha(prior) == panel["typesetter"]
        sep = b"\nclass Probe:"
        assert sep in prior and prior.partition(sep)[0] == now.partition(sep)[0]
    for item in panel["questions"]:
        sealed = checked(ROOT / (item["ink"] + ".png"), item["ink"])
        assert pictured(item["question"]) == sealed
    return panel


def calls():
    questions = check_panel()["questions"]
    roster = sources()
    for mode in VIEWS:
        for x in questions:
            i = x["report"]
            index = i % 13 + 1 if mode == "other" else i
            doc = roster[index - 1]
            assert doc["i"] == index
            if mode == "type":
                page = json.loads(checked(ROOT / f"{index}.json", doc["material"]))[
                    "text"
                ]
                page_key = sha(page.encode())
            else:
                f = ROOT / Path(doc["url"]).name
                assert sha(f) == doc["sha"] and doc["page"] == 2
                page = PDFPage(f, 2)
                page_key = x["other" if mode == "other" else "page"]
                assert doc["image"] == page_key
            ask = (
                x["question"]
                if mode in ("page", "type")
                else checked(ROOT / (x["ink"] + ".png"), x["ink"])
            )
            meta = dict(
                id=x["id"],
                view=mode,
                page=page_key,
                source=index,
                query=sha(ask.encode() if isinstance(ask, str) else ask),
            )
            yield meta, page, ask


def main(pin):
    assert pin == PANEL and __debug__ and not torch.cuda.is_available()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1")
    os.umask(0o077)
    torch.set_num_threads(1)
    t = perf_counter()
    start = information(os.getpid())
    assert start["memory.max"] <= 10 << 30
    inputs = {str(f): sha(f) for f in DEPENDS}
    RUN.mkdir(mode=0o700, exist_ok=False)
    reader = Reader("printed")
    reader._desk.load("printed")
    pin = workbook.READERS["printed"]["pin"]
    restored = perf_counter() - t
    rows = []
    for meta, page, ask in calls():
        folder = meta["view"] + "-" + meta["id"]
        tic = perf_counter()
        try:
            r = reader.ask(page, ask)
        except (OSError, ValueError) as x:
            rows.append(
                dict(
                    **meta,
                    folder=None,
                    error=type(x).__name__,
                    notice=str(x)[:200],
                    seconds=perf_counter() - tic,
                )
            )
        else:
            end = perf_counter()
            assert (
                r.record["native"]
                and r.record["release"] == pin
                and not r.record["offered_previous"]
            )
            if meta["view"] != "type":
                assert (
                    r.record["document"]["raster"] == meta["page"]
                    and r.record["input"] == "image"
                )
            dst = r.save(RUN / folder)
            rows.append(
                dict(
                    **meta,
                    folder=folder,
                    error=None,
                    packet=sha(dst / "record.json"),
                    seconds=end - tic,
                )
            )
            del r
        if len(rows) % 13 == 0:
            print("served", len(rows), round(perf_counter() - t, 2), flush=True)
    assert len(rows) == 104 and inputs == {str(f): sha(f) for f in DEPENDS}
    digest = dump(RUN / "calls.json", rows)
    count = sum(f.stat().st_size for f in ROOT.rglob("*") if f.is_file())
    assert count < 2 << 30 and not torch.cuda.is_initialized()
    print(
        dump(
            PUBLIC / "applications.json",
            dict(
                panel=PANEL,
                inputs=inputs,
                model=pin,
                calls=digest,
                attempts=len(rows),
                failures=sum(bool(x["error"]) for x in rows),
                restore_s=restored,
                wall_s=perf_counter() - t,
                terminal=information(os.getpid()),
                bytes_local=count,
            ),
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
