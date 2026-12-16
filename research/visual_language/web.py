"""Exercise the live Studio with fixed public inputs and test its transmitted pixels."""

from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import sys
from time import perf_counter
from urllib.request import urlopen

import orjson
from PIL import Image
from playwright.sync_api import sync_playwright

from radial.ilm.paper import photo
from radial.ilm.tokens import vocabulary
from radial.stream_folio import Glyph
from radial.stream_ink_sheet import unpack
from research.check_ilm_workspace_web import BASE, status
from research.check_ink_wheel import MARK
from . import studio

HOME = studio.cache.PUBLIC / "studio"
OUT = HOME / "browser.json"
FIXED = ("note", "letter", "river", "fill", "ink")


def data(row):
    return {k: v for k, v in row.items() if k != "seconds"}


def decode(view):
    assert view
    if view["count"] == 0:
        assert view["file"] is None
        return None
    body = unpack(b64decode(view["file"], validate=True))
    assert len(body) == view["count"] and body.fingerprint == view["fingerprint"]
    return body


def verify(obj, row):
    assert (
        row["event"] == "visual" and row["task"] == obj["task"] and row["anonymous"] == obj["anonymous"]
    )
    scenes = {}
    cells = 0
    for name in ("question", "source"):
        if obj[name] is None:
            assert row[name] is None
            continue
        part = row[name]
        source = decode(part["working"])
        raw = decode(part["original"]) if part["original"] else source
        assert len(source) == len(raw)
        scenes[name] = source, raw
        cells += len(source)
        if obj["anonymous"]:
            assert not set(part).intersection(("reading", "letters", "tokens"))
        for page in part["pages"]:
            assert page["boxes"]
            image = next(p["image"] for p in obj[name]["parts"] if "image" in p)
            with Image.open(BytesIO(b64decode(image, validate=True))) as opened:
                pixels = photo(opened)
            assert sha256(pixels.tobytes()).hexdigest() == page["source"]
            for i, x, y, r, b in page["boxes"]:
                assert Glyph.from_image(pixels.crop((x, y, r, b))) == raw.cells[i]
    if "answer" in row:
        ans = row["answer"]
        tape = decode(ans)
        if obj["anonymous"]:
            assert not set(ans).intersection(("reading", "letters", "tokens"))
        if tape:
            cells += len(tape)
            if row["task"] == "complete":
                filled = decode(row["filled"])
                assert filled.take(ans["sites"]) == tape and ans["sites"] == obj["sites"]
                original = scenes["source"][0]
                assert len(filled) == len(original)
                for i in set(range(len(filled))) - set(ans["sites"]):
                    assert original.cells[i] == filled.cells[i]
            else:
                original = decode(row["before"]) if row.get("before") else tape
                for g, old, origin in zip(tape.cells, original.cells, ans["origins"], strict=True):
                    assert g.digest == origin["emitted"] and old.digest == origin["observed"]
                    if origin["field"] in scenes:
                        current, seen = scenes[origin["field"]]
                        pos = origin["position"]
                        assert old == seen.cells[pos]
                        if row["task"] == "read":
                            assert current.cells[pos] == g
        if row["task"] == "read":
            assert tape and len(tape) and all(x["field"] == "source" for x in ans["origins"])
    return cells


def run(seal):
    t = perf_counter()
    cg = studio.bounds(8, False)
    if not __debug__ or studio.sha(studio.OUT) != seal:
        raise ValueError("Supply a checked Studio release")
    release = studio.read(studio.OUT)
    assert status() == release["retained"] and release["registration"] == studio.REGISTRATION
    for path, pin in (release["original"] | release["visual"]).items():
        with urlopen(BASE + path, timeout=10) as response:
            assert sha256(response.read()).hexdigest() == pin
    if OUT.exists():
        raise FileExistsError(OUT)
    HOME.mkdir(exist_ok=True)
    checks = []
    pictures = {}
    errors = []
    rows = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            version = browser.version
            page = browser.new_page(viewport=dict(width=1440, height=1000))
            page.set_default_timeout(75000)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on(
                "request",
                lambda req: errors.append("external request")
                if not req.url.startswith((BASE + "/", "data:", "blob:"))
                else None,
            )
            page.goto(BASE + "/visual?lang=en")

            def ask(key, action=None, capture=False):
                with page.expect_response(BASE + "/api/glyph") as pending:
                    if action is None:
                        page.locator("#run").click()
                    else:
                        action()
                response = pending.value
                page.locator("#results[aria-busy=false]").wait_for(state="attached")
                obj = response.request.post_data_json
                row = orjson.loads(response.body())
                assert response.ok and "error" not in row and row["model"] == release["model"]
                count = verify(obj, row)
                assert page.locator("#error").is_hidden() and not errors
                if row.get("answer", {}).get("count", 0):
                    canvas = page.locator("#answer canvas").first
                    canvas.wait_for(state="visible")
                    assert canvas.evaluate("(c)=>c.width>0&&c.height>0")
                if capture:
                    assert page.evaluate("document.body.scrollWidth<=innerWidth")
                    path = HOME / (key + ".png")
                    page.screenshot(path=path, full_page=True, animations="disabled")
                    pictures[key] = studio.sha(path)
                word = row.get("answer", {})
                assert not errors
                stamp = studio.package.probe.stamp
                checks.append(
                    dict(
                        name=key,
                        request=stamp(obj),
                        result=stamp(data(row)),
                        seconds=row["seconds"],
                        cells=count,
                        answer_cells=word.get("count"),
                        answer=word.get("fingerprint"),
                        stop=word.get("stop"),
                    )
                )
                rows[key] = row
                print("verified", key, count, word.get("count"), flush=True)
                return obj, row

            for key in FIXED:
                page.locator("#sample").select_option(key)
                obj, row = ask(key, capture=True)
                if key == "note":
                    assert checks[-1]["result"] == release["direct"]
                if key == "letter":
                    assert set(obj["source"]["parts"][0]) == {"image"}
                    assert row["source"]["pages"] and page.locator("canvas.paper").count()
            page.locator("#sample").select_option("fill")
            old = page.locator("#source-0").input_value()
            page.locator("#source-0").fill("XYZ" + old[3:])
            _, redrawn = ask("concealed")
            assert (
                redrawn["answer"] == rows["fill"]["answer"]
                and redrawn["filled"] == rows["fill"]["filled"]
            )
            page.locator("#sample").select_option("note")
            ask("initial")
            src = page.locator('[data-stream="source"]')
            first = src.get_by_role("button", name="Source 1", exact=True)
            if not first.count():
                src.locator(".pages button").first.click()
            first.click()
            src.locator(".run input").fill("天")
            _, changed = ask("edit", lambda: src.get_by_text("Edit & rerun", exact=True).click())
            assert changed["source"]["changed"] == [0]
            _, undone = ask("undo", lambda: src.get_by_text("Undo edit", exact=True).click())
            assert data(undone) == data(rows["initial"]) == data(rows["note"])
            page.set_viewport_size(dict(width=380, height=844))
            page.locator("#lang").click()
            page.locator("#sample").select_option("river")
            page.locator("#ink").check()
            _, mobile = ask("phone", capture=True)
            assert mobile["answer"]["fingerprint"] == rows["river"]["answer"]["fingerprint"]
            page.locator("#answer .tools").first.get_by_text("用作原文", exact=True).click()
            obj, reused = ask("reuse")
            assert obj["source"] == {"parts": [dict(ink=mobile["answer"]["file"])]}
            assert reused["source"]["working"]["fingerprint"] == mobile["answer"]["fingerprint"]
            page.locator("#source .part select").first.select_option("mark")
            page.locator("#source-0").set_input_files(MARK)
            page.locator("#question .part select").first.select_option("tokens")
            ids = vocabulary().encode("Show the mark.")
            page.locator("#question-0").fill(", ".join(map(str, ids)))
            obj, unknown = ask("unassigned")
            assert obj["question"] == dict(parts=[dict(tokens=ids)])
            with Image.open(MARK) as im:
                g = Glyph.from_image(photo(im))
            assert decode(unknown["answer"]).cells == (g,)
            assert not errors
        finally:
            browser.close()
    cost = studio.receipt(cg, t)
    assert cost["seconds"] < 600 and cost["swap_bytes"] == 0 and len(checks) == 12
    result = dict(
        release=seal,
        sources=studio.sha(__file__),
        page=BASE + "/visual",
        browser=version,
        cases=checks,
        pictures=pictures,
        mark=studio.sha(MARK),
        cost=cost,
    )
    studio.write(OUT, result)
    print("verified", len(checks), len(pictures), studio.sha(OUT), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
