"""Verify saved visual replies in a browser without running a network or writer."""

from __future__ import annotations

from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct
import sys

from PIL import Image
from playwright.sync_api import sync_playwright

from radial.stream_ink_sheet import unpack


def verify(folder):
    root = Path(folder).resolve()
    replay = json.loads((root / "result.json").read_bytes())
    for k, pin in replay["files"].items():
        assert Path(k).name == k and sha256((root / k).read_bytes()).hexdigest() == pin
    data = (root / "index.html").read_text("utf-8")
    start = data.index('id="report"')
    report = json.JSONDecoder().raw_decode(data[data.index("{", start) :])[0]
    assert report["sha"] == replay["weights"] and replay["stop"] == report["stop"]
    assert report["cells"] == replay["suffix"].get("readings", {}).get("cells")
    assert report["events"] == replay["suffix"]["boundaries"]["events"]
    for key, image in report["bank"].items():
        with Image.open(BytesIO(b64decode(image["src"], validate=True))) as im:
            assert im.size == (image["w"], image["h"]) and im.mode == "RGBA"
            assert sha256(struct.pack("<II", *im.size) + im.tobytes()).hexdigest() == key
    for field, name in (
        ("page", "question"),
        ("source", "source"),
        ("prefix", "prior"),
        ("new", "answer"),
    ):
        file = root / (name + ".html")
        cells = unpack(file.read_bytes()).cells if file.exists() else []
        assert [g.digest for g in cells] == report[field]
        assert all(k in report["bank"] for k in report[field])
    assert len(report["new"]) == len(report["where"]) == len(report["origins"])
    for key, record, view in zip(
        report["new"], replay["suffix"]["origins"], report["origins"], strict=True
    ):
        assert key == record["emitted"]
        assert all(record[k] == v for k, v in view.items())
        if view["action"] == "lift":
            assert (
                key == report["page" if view["field"] == "question" else view["field"]][view["position"]]
            )
    after = []
    for i, event in enumerate(report["events"]):
        if event == "stamp":
            after.append(i)
        elif isinstance(event, int) and not isinstance(event, bool):
            after.extend([i] * event)
        else:
            assert event in ("field", "lookup")
    assert after == report["where"]
    return report


def watch(folder, out=None):
    root = Path(folder).resolve()
    record = verify(root)
    if out is not None:
        dest = Path(out)
        dest.mkdir(exist_ok=False, parents=True)
    errors = []
    with sync_playwright() as w:
        browser = w.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        stats = {
            "engine": browser.version,
            "report": sha256((root / "index.html").read_bytes()).hexdigest(),
        }
        for width, height in ((1380, 940), (390, 844)):
            page = browser.new_page(viewport=dict(width=width, height=height), offline=True)
            page.set_default_timeout(3000)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on(
                "request",
                lambda r: errors.append(r.url) if r.url.startswith(("http:", "https:")) else None,
            )
            page.goto((root / "index.html").as_uri(), wait_until="load")
            assert not errors, errors
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert page.evaluate("[...document.images].every(im=>im.naturalWidth>0 && im.complete)")
            assert page.locator("#new .tile").count() == len(record["new"])
            group = "new" if record["new"] else "page"
            tiles = page.locator("#" + group + " .tile")
            positions = {0, len(record[group]) - 1}
            for kind in ("lift", "draw"):
                positions.update([i for i, r in enumerate(record["origins"]) if r["action"] == kind][:1])
            if out is not None:
                file = dest / (str(width) + ".png")
                page.screenshot(path=file, full_page=True)
                stats[str(width)] = sha256(file.read_bytes()).hexdigest()
            for pos in sorted(positions):
                tiles.nth(pos).click()
                assert record[group][pos][:18] in page.locator("#info").inner_text()
                assert (
                    page.locator("#large img")
                    .get_attribute("src")
                    .endswith(record["bank"][record[group][pos]]["src"])
                )
                if group == "new" and record["origins"][pos]["action"] == "lift":
                    assert page.locator(".match").count() == 1
                if width < 760:
                    assert page.locator("#side.mobile").count() == 1
                    page.locator("#close").click()
            page.locator("#page .tile").first.click()
            if len(record["page"]) >= 2:
                page.keyboard.press("ArrowRight")
                assert record["page"][1][:18] in page.locator("#info").inner_text()
            page.keyboard.press("Escape")
            page.locator("#size").fill("74")
            assert page.locator("#page .tile").first.evaluate("e=>e.offsetWidth") == 74
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert not errors, errors
            page.close()
        browser.close()
    return stats


if __name__ == "__main__":
    print(json.dumps(watch(*sys.argv[1:])))
