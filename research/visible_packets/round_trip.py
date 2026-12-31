"""Reopen published answers with the public, offline EQG viewer.

Run from the project root with python -m research.visible_packets.round_trip DIRECTORY.
The browser has no network access. No weights, labels or model process are needed.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "docs/marks.html"
RELEASE = "ea5b1b251647294db2fd3291c665e69b7a5d4c37360f7a2f48dad28d468e0761"
DATA = ROOT / "evidence/stream-v1"
SCREEN = DATA / "visual-desk/camera"
PAIRED = DATA / "retained-answers/example"
HAN = DATA / "point-and-read/examples"


def digest(b):
    return sha256(b).hexdigest()


def targets():
    yield DATA / "marked-evidence/example/002/answer.eqg"
    for i in range(4):
        yield SCREEN / f"ask{i}/answer.eqg"
    for lang in ("en", "zh"):
        for i in range(1, 8):
            p = PAIRED / lang / f"picture{i}.eqg"
            # An unanswered question has no answer file.
            if p.exists():
                yield p
    for i in range(2):
        yield HAN / f"{i}-standard/compact/answer.eqg"


CANVAS = """async element => {
  const w=element.width, h=element.height;
  const raw=element.getContext('2d').getImageData(0,0,w,h).data;
  const a=new Uint8Array(8+raw.length), v=new DataView(a.buffer);
  v.setUint32(0,w,true);v.setUint32(4,h,true);a.set(raw,8);
  const b = new Uint8Array(await crypto.subtle.digest('SHA-256',a));
  return {width:w, height:h, digest:Array.from(b,n=>n.toString(16).padStart(2,'0')).join(''),
          opaque:raw.every((x,i)=>i%4!==3||x===255)};
}"""


def open_file(page, path):
    previous = page.locator("#facts small").element_handle()
    page.locator("#file").set_input_files(path)
    page.wait_for_function(
        "old => !old.isConnected || !document.querySelector('#error').hidden",
        arg=previous,
        timeout=10000,
    )
    previous.dispose()
    assert not page.locator("#error").is_visible(), page.locator(
        "#error"
    ).text_content()
    return int(page.locator("#slider").get_attribute("max"))


def examine(page, raw, n):
    assert raw[:8] == b"eqglyph\x01" and 0 < n < 512
    h = sha256(b"folio/1")
    cells = []
    for i in range(n):
        if i:
            page.locator("#next").click()
        assert page.locator("#position").inner_text().strip() == f"{i+1} / {n}"
        printed = page.locator("#facts small").get_attribute("title")
        c = page.locator("#lens").evaluate(CANVAS)
        # Browsers may premultiply alpha. Hashes of the input are still exact.
        if c["opaque"]:
            assert c["digest"] == printed, (i, c, printed)
        cells.append(dict(sha=printed, canvas=c))
        h.update(bytes.fromhex(printed))
    assert h.digest() == raw[72:104]
    return cells


def download(page, button):
    with page.expect_download(timeout=9000) as event:
        page.locator(button).click()
    file = event.value
    data = file.path().read_bytes()
    file.delete()
    return data


def standard(page, paths):
    rows = []
    for path in paths:
        n = open_file(page, path)
        data = path.read_bytes()
        cells = examine(page, data, n)
        saved = download(page, "#save")
        assert saved == data
        rows.append(
            dict(
                path=path.relative_to(ROOT).as_posix(),
                sha256=digest(data),
                surface=data[72:104].hex(),
                cells=cells,
            )
        )
    return rows


def reverse(page, folder, name, dataset):
    p = ROOT / dataset[-2]["path"]
    assert open_file(page, p) == 2
    page.locator("#next").click()
    page.locator("#clip").click()
    page.locator("#prev").click()
    page.locator("#clip").click()
    expected = dataset[-1]["cells"]
    assert expected == list(reversed(dataset[-2]["cells"]))
    page.locator("#export").scroll_into_view_if_needed()
    out = download(page, "#export")
    path = folder / f"{name}.eqg"
    path.write_bytes(out)
    page.locator("#empty").click()
    cells = examine(page, out, open_file(page, path))
    assert cells == expected and out[72:104].hex() == dataset[-1]["surface"]
    paper = folder / f"{name}.png"
    page.screenshot(path=paper, full_page=True)
    return dict(
        reversed_sha256=digest(out),
        surface=out[72:104].hex(),
        compared=dataset[-1]["path"],
        picture=digest(paper.read_bytes()),
    )


def run(browser, folder, name, paths):
    mobile = name == "phone"
    context = browser.new_context(
        offline=True,
        viewport=dict(width=390 if mobile else 1280, height=844 if mobile else 852),
        device_scale_factor=1,
        is_mobile=mobile,
        has_touch=mobile,
    )
    try:
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)[:100]))
        page.set_default_timeout(7000)
        page.goto(PAPER.as_uri(), wait_until="load")
        page.wait_for_selector('body[data-ready="true"]')
        if mobile:
            page.locator("#lang").click()
        rows = standard(page, paths)
        change = reverse(page, folder, name, rows)
        assert not errors, errors
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
        return rows, change
    finally:
        context.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    if not __debug__ or digest(PAPER.read_bytes()) != RELEASE:
        raise ValueError("Use the original viewer and enable assertions.")
    paths = list(targets())
    assert len(paths) == 18
    folder.mkdir(mode=0o700, parents=True)
    info = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--disable-gpu"])
        try:
            rows, info["desktop"] = run(browser, folder, "desktop", paths)
            phone, info["phone"] = run(browser, folder, "phone", paths)
            assert phone == rows
            version = browser.version
        finally:
            browser.close()
    cells = [c for r in rows for c in r["cells"]]
    totals = dict(
        answers=len(paths),
        marks=len(cells),
        opaque=sum(c["canvas"]["opaque"] for c in cells),
        rgba_matches=sum(c["sha"] == c["canvas"]["digest"] for c in cells),
    )
    result = dict(
        viewer=RELEASE,
        script=digest(Path(__file__).read_bytes()),
        chromium=version,
        per_view=totals,
        composition=info,
        rows=rows,
    )
    (folder / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(version, totals)


if __name__ == "__main__":
    main()
