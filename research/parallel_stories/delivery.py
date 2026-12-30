"""Use the first eligible pair of PNGs again, from a fresh CLI and two browser sizes."""

from base64 import b64decode
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from . import study as s, emit as e
from .study import c


def inspect(folder, trace):
    from playwright.sync_api import sync_playwright

    measurements = []
    with sync_playwright() as engine:
        browser = engine.chromium.launch(headless=True)
        try:
            for label, w, h in (("desk", 1376, 920), ("phone", 390, 844)):
                errors = []
                page = browser.new_page(viewport=dict(width=w, height=h), offline=True)
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto((folder / "index.html").as_uri())
                page.wait_for_function(
                    "document.querySelector('#detail').textContent.length > 0"
                )
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                el = page.locator("#slices image")
                assert (
                    b64decode(el.get_attribute("href").split(",")[1], validate=True)
                    == (folder / "answer.png").read_bytes()
                )
                steps = page.locator("[data-strip]")
                assert steps.count() == len(trace["answer"]["strips"])
                assert (
                    page.locator("#slices .active rect").count()
                    == trace["answer"]["strips"][0]["end"]
                )
                page.screenshot(path=folder / (label + ".png"), full_page=True)
                steps.last.click()
                assert page.locator("#slices .active rect").count() == 0
                assert (
                    str(trace["answer"]["strips"][-1]["action"])
                    in page.locator("#detail").inner_text()
                )
                for k in ("question", "page"):
                    zoom = page.locator('[data-zoom="' + k + '"]')
                    zoom.click()
                    assert zoom.get_attribute("aria-pressed") == "true"
                    zoom.click()
                    page.locator("#" + k + " ~ details summary").click()
                    assert page.locator("#" + k + "read").is_visible()
                page.close()
                assert not errors
                measurements.append(
                    dict(view=label, px=[w, h], image=c.sha(folder / (label + ".png")))
                )
            return browser.version, measurements
        finally:
            browser.close()


def main(pin):
    # The command owns the GPU reservation. The harness only reads files.
    assert os.environ.pop("CUDA_VISIBLE_DEVICES") == "0"
    start = s.start(
        "delivery",
        s.path("check"),
        s.path("result"),
        s.path("seal"),
        s.path("read"),
        *e.dependencies(),
        "radial/vision_device.py",
        "research/vision_paths.py",
        s.R / "delivery.py",
    )
    test = s.read("check", pin)
    result = s.read("result", test["result"])
    seal = s.read("seal", result["seal"])
    answers = s.read("read", seal["read"])
    reserved = s.read("reserve", answers["reserve"])
    assert (
        test["verified"]
        and seal["verified"]
        and test["qualified"] == result["qualifies"]
    )
    replies = c.consume(s.W / e.ROWS, answers["files"][e.ROWS])
    for (identity, p, q), row in zip(e.originals(reserved), replies, strict=True):
        if row.get("artifacts", {}).get("summary", {}).get("marks", 0):
            break
    else:
        raise RuntimeError("No answered request available")
    assert p and q and all(row[k] == v for k, v in identity.items())
    previous = row["artifacts"]
    with TemporaryDirectory(dir=s.W) as name:
        home = Path(name).resolve()
        (home / "input.png").write_bytes(p)
        (home / "asked.png").write_bytes(q)
        tm = perf_counter()
        child = subprocess.run(
            [
                Path("tools/ilm-story").resolve(),
                "--page",
                "input.png",
                "--read",
                "asked.png",
                "--out",
                "record",
                "--compare",
            ],
            env=os.environ | {"CUDA_VISIBLE_DEVICES": "0"},
            cwd=home,
            stdout=subprocess.PIPE,
            check=True,
            timeout=240,
        )
        wall = perf_counter() - tm
        folder = home / "record"
        observed = json.loads(child.stdout)
        trace = json.loads((folder / "trace.json").read_bytes())
        equal = dict(
            summary=observed == previous["summary"],
            trace=trace == previous["record"],
            packets=all(c.sha(folder / k) == v for k, v in previous["files"].items()),
            card=c.sha(folder / "index.html") == previous["display"],
        )
        version, views = inspect(folder, trace)
        target = s.W / "fresh"
        assert not target.exists()
        folder.rename(target)
    files = {str(p.relative_to(s.W)): c.sha(p) for p in target.iterdir()}
    s.finish(
        "delivery",
        start,
        check=pin,
        first_nonempty=identity,
        mode=answers["mode"],
        files=files,
        checks=equal,
        seconds=wall,
        chromium=version,
        displays=views,
        qualified=test["qualified"] and all(equal.values()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
