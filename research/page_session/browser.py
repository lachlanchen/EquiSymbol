"""Replay fixed inputs on the installed page service. Publish only sample results."""

from __future__ import annotations
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from urllib.request import urlopen

from PIL import Image
import orjson
from playwright.sync_api import sync_playwright

from radial.ilm.paper import photo
from radial.ilm.tokens import vocabulary
from research.check_ilm_workspace_web import BASE, status
from research.visual_language.web import studio, decode
from .check import EXAMPLES, sha, write

URLS = {
    "/folio" + ("" if suffix == "html" else "." + suffix): Path("radial/desk/folio." + suffix)
    for suffix in ("js", "css", "html")
}
URLS["/folio-coat.png"] = EXAMPLES / "print.png"
PROP = [Path(__file__), Path("radial/stream_folio_desk.py"), Path("equisymbol/reading_session.py")]


def footprint(seal):
    assert __debug__ and sha(studio.OUT) == seal
    release = studio.read(studio.OUT)
    assert release["retained"] == status()
    before = release["original"] | release["visual"]
    after = {key: sha(path) for key, path in URLS.items()}
    for path, pin in (before | after).items():
        with urlopen(BASE + path, timeout=20) as reply:
            assert sha256(reply.read()).hexdigest() == pin
    return dict(
        studio=seal, retained=len(before), ui=after, software={str(k): sha(k) for k in PROP}
    ), release["model"]


def grade(obj, out, model):
    assert obj["op"] == out["event"] == "folio"
    assert out["model"] == model and out["policy"] == "always"
    assert obj["anonymous"] == out["anonymous"]
    physical = decode(out["original"])
    working = decode(out["working"])
    assert len(working) == len(physical)
    if "image" in obj["source"]:
        im = photo(Image.open(BytesIO(b64decode(obj["source"]["image"], validate=True))))
        assert len(out["boxes"]) == len(physical)
        for glyph, box in zip(physical.cells, out["boxes"], strict=True):
            assert glyph.original() == im.crop(box).convert("RGBA")
    if out["anonymous"]:
        assert "tokens" not in out["working"] and "letters" not in out["working"]
    readings = []
    for question, reply in zip(obj["questions"], out["rows"], strict=True):
        assert reply["stop"] == "quoted"
        i, j = reply["start"], reply["end"]
        assert 0 <= i < j <= len(working)
        proposed = decode(reply["selected"])
        evidence = decode(reply["observed"])
        assert proposed == working.take(range(i, j)) and evidence == physical.take(range(i, j))
        if out["anonymous"]:
            assert "letters" not in reply and "tokens" not in reply
        else:
            assert len(reply["letters"]) == len(proposed)
            if None not in reply["letters"]:
                assert vocabulary().decode(reply["tokens"]) == "".join(reply["letters"])
        readings.append(
            dict(
                query=question,
                at=[i, j],
                source=evidence.fingerprint,
                visual=proposed.fingerprint,
                letters=reply.get("letters"),
                concentration=reply["concentration"],
                seconds=reply["seconds"],
            )
        )
    return dict(
        printed="image" in obj["source"],
        observations=len(physical),
        changes=out["changes"],
        original=physical.fingerprint,
        working=working.fingerprint,
        elapsed=out["seconds"],
        camera=out["camera_seconds"],
        answers=readings,
    )


def main(seal, folder):
    pins, model = footprint(seal)
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    if (path / "report.json").exists():
        raise FileExistsError(path)
    rows = {}
    errors = []
    shots = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        version = browser.version
        try:
            p = browser.new_page(viewport=dict(width=1400, height=995), accept_downloads=True)
            p.set_default_timeout(24000)
            p.on("pageerror", lambda e: errors.append(str(e)))
            p.on(
                "request",
                lambda req: errors.append("external call")
                if not req.url.startswith((BASE + "/", "data:", "blob:"))
                else None,
            )

            def shot(key):
                assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
                p.screenshot(path=path / (key + ".png"), full_page=True)
                shots[key] = sha(path / (key + ".png"))

            def ask(key, click=lambda: p.locator("#form .go").click()):
                with p.expect_response(BASE + "/api/glyph") as item:
                    click()
                response = item.value
                obj = response.request.post_data_json
                out = orjson.loads(response.body())
                p.locator("#result[aria-busy=false]").wait_for(state="attached")
                assert response.ok and not out.get("error"), out.get("error")
                assert not p.locator("#error").is_visible(), p.locator("#error").inner_text()
                row = grade(obj, out, model)
                assert p.locator("#traces .tile").count() == row["observations"]
                assert p.locator("#quotes .card").count() == len(row["answers"])
                assert not p.evaluate("document.documentElement.scrollWidth>innerWidth"), key
                assert not errors, errors
                rows[key] = row
                print(key, row["observations"], [x["at"] for x in row["answers"]], flush=True)
                return out

            def auto(name, source, language="en"):
                path = f"/folio?lang={language}&sample={source}&run=1"
                return ask(name, lambda: p.goto(BASE + path))

            letter = auto("letter", "letter")
            shot("letter")
            p.locator("#quotes .pick").nth(1).click()
            p.locator("#quotes .card.active").nth(0).wait_for()
            assert p.locator("#quotes .pick").nth(1).get_attribute("aria-pressed") == "true"
            coat = auto("coat", "coat")
            row = coat["rows"][0]
            assert row["start"] < row["end"]
            p.locator("#quotes .pick").nth(1).click()
            shot("coat")
            p.locator("#traces .tile").nth(row["start"]).click()
            p.locator("#mark").set_input_files(EXAMPLES / "mark.png")
            edited = ask("mark", lambda: p.locator("#change .go").click())
            assert decode(edited["original"]) == decode(coat["original"])
            assert edited["changes"] == [row["start"]]
            assert decode(edited["working"]).cells[row["start"]].original() == photo(
                Image.open(EXAMPLES / "mark.png")
            )
            assert edited["working"]["letters"][row["start"]] is None
            p.locator("#traces .tile").nth(row["start"]).click()
            restored = ask("restore", lambda: p.locator("#reset").click())
            assert restored["original"] == coat["original"] and restored["working"] == coat["working"]
            for old, new in zip(coat["rows"], restored["rows"], strict=True):
                assert old["selected"] == new["selected"] and old["observed"] == new["observed"]
                assert old["score"] == new["score"]

            p.locator("#quotes .card details summary").first.click()
            with p.expect_download() as event:
                p.locator("#quotes .downloads button").first.click()
            assert event.value.path().read_bytes() == b64decode(row["observed"]["file"])
            p.locator("#quotes .downloads button").nth(1).click()
            assert p.locator("#mode").input_value() == "ink"
            reused = ask("reuse")
            assert decode(reused["original"]) == decode(row["observed"])

            p.locator("#sample").select_option("letter")
            p.locator("#mode").select_option("text")
            typed = ask("typed")
            ids = vocabulary().encode(p.locator("#source").input_value())
            p.locator("#mode").select_option("tokens")
            p.locator("#source").fill(", ".join(map(str, ids)))
            tokens = ask("tokens")
            assert typed["working"] == tokens["working"]
            assert [e["selected"] for e in typed["rows"]] == [e["selected"] for e in tokens["rows"]]
            p.locator("#mode").select_option("image")
            p.locator("#upload").set_input_files(EXAMPLES / "print.png")
            uploaded = ask("upload")
            assert decode(uploaded["original"]) == decode(coat["original"])

            p.locator("#lang").click()
            auto("river", "river", "zh")
            shot("river")
            p.set_viewport_size(dict(width=375, height=844))
            ask("anonymous", lambda: p.locator("#spell").uncheck())
            shot("mobile")
            assert letter["working"]["count"] > 10
            assert not errors, errors
        finally:
            browser.close()
    assert footprint(seal)[0] == pins
    report = dict(bindings=pins, model=model["total"], shots=shots, inputs=rows, browser=version)
    write(path / "report.json", report)
    print(
        "verified", len(rows), sum(len(r["answers"]) for r in rows.values()), sha(path / "report.json")
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
