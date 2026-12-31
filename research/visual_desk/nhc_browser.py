"""Show the first complete hit and first miss through the ordinary desk."""

from __future__ import annotations

from base64 import b64decode
import json
import sys
import os
from pathlib import Path
from time import perf_counter
from playwright.sync_api import sync_playwright
from .browser import Probe, information
from .held import source, start, denied
from .nhc import checked, sha, dump, PUBLIC, ROOT
from .nhc_panel import sources
from .nhc_read import PANEL, RUN, check_panel


def immutable(record):
    return {
        k: v
        for k, v in record.items()
        if k not in {"blobs", "document", "restore_s", "seconds", "warm_s", "files"}
    }


def chosen(pin):
    doc = json.loads(checked(PUBLIC / "reports-result.json", pin))
    app = json.loads(checked(PUBLIC / "applications.json", doc["applications"]))
    assert app["panel"] == PANEL and doc["verified"]
    assert all(sha(Path(f)) == key for f, key in app["inputs"].items())
    q = check_panel()["questions"]
    rows = json.loads(checked(ROOT / "judgments.json", doc["rows"]))
    for tag, want in (("success", True), ("failure", False)):
        first = next(
            (x for x in rows if x["view"] == "both" and x["hit"] == want), None
        )
        assert doc["cases"][tag] == (first["id"] if first else None)
        if first is None:
            continue
        (query,) = [x for x in q if x["id"] == first["id"]]
        assert first["source"] == query["report"] and query["ink"] == first["query"]
        page = checked(ROOT / (str(first["source"]) + ".png"), query["page"])
        ask = checked(ROOT / (query["ink"] + ".png"), first["query"])
        output = (
            json.loads(checked(RUN / first["folder"] / "record.json", first["packet"]))
            if not first["error"]
            else None
        )
        yield tag, first, page, ask, output


def pick(probe, idx, page):
    """Attach the publisher's actual document, then select its printed page."""
    doc = sources()[idx - 1]
    f = ROOT / Path(doc["url"]).name
    assert doc["i"] == idx and sha(f) == doc["sha"] and doc["page"] == 2
    probe.click("clear")
    probe.box("model").select_option("printed")
    paper = probe.box("paper")
    paper.locator("input[type=file]").set_input_files(f)
    field = probe.box("sheet-number")
    load = paper.get_by_role("button", name="Open page")
    for n in (1, 2):
        if n == 1:
            assert field.input_value() == "1"
        else:
            field.fill("2")
        assert not paper.locator(".attachment").is_visible()
        load.click()
        paper.locator(".attachment span").filter(
            has_text=f.name + " · " + str(n) + " / "
        ).wait_for()
        raw = b64decode(
            paper.locator(".attachment img").evaluate("e=>e.src.split(',')[1]"),
            validate=True,
        )
        assert (raw == page) == (n == 2)
        probe.check()
    return doc["sha"]


def run(probe, dest, selection):
    results = []
    for tag, row, page, ask, expected in selection:
        if probe.phone:
            start(probe, "printed", page)
            pdf = None
        else:
            pdf = pick(probe, row["source"], page)
        source(probe, "askbox", ask)
        t = perf_counter()
        if expected is not None:
            r, info = probe.send(tag, dest)
            assert immutable(r) == immutable(expected)
            assert r["input"] == r["question_input"] == "image"
            assert sha(probe.down("EQG")) == row["answer"]
            assert sha(probe.down("PNG")) == row["image"]
            meta = json.loads(probe.down("Record"))
            assert meta["strips"] == r["strips"]
            if pdf:
                assert meta["document"] == expected["document"]
                assert meta["document"]["pdf"] == pdf and meta["document"][
                    "raster"
                ] == sha(page)
            else:
                assert "document" not in meta
            assert r["strips"]["page"]["packet"] == expected["strips"]["page"]["packet"]
            probe.box("plane").select_option("page")
            probe.box("pageimg").evaluate("e=>e.decode()")
            result = dict(
                answer=row["answer"], packets=info["packets"], action=r["action"]
            )
        else:
            result = dict(error=denied(probe), action="input_failure")
        shot = dest / (tag + ".png")
        probe.snap(shot)
        results.append(
            dict(
                tag=tag,
                id=row["id"],
                phone=probe.phone,
                page=sha(page),
                pdf=pdf,
                question=sha(ask),
                seconds=perf_counter() - t,
                matched=True,
                display=sha(shot),
                **result,
            )
        )
    return results


def main(pid, pin, name):
    assert __debug__ and name.isalnum()
    dest = ROOT / name
    dest.mkdir(mode=0o700, exist_ok=False)
    pairs = list(chosen(pin))
    assert pairs
    rows = []
    with sync_playwright() as pw:
        b = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            for phone in (False, True):
                d = dest / ("phone" if phone else "desktop")
                d.mkdir()
                tab = Probe(b, False, phone)
                rows += run(tab, d, pairs)
                tab.close()
        finally:
            b.close()
    print(
        len(rows),
        dump(
            dest / "result.json",
            dict(
                initial=pin,
                verified=True,
                source=sha(Path(__file__)),
                browser=sha(Path("research/visual_desk/browser.py")),
                rows=rows,
                reader=information(pid),
                client=information(os.getpid()),
            ),
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
