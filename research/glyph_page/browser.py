"""Use the real loopback table after startup. Store the UI's own outputs locally."""

from __future__ import annotations

from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from time import monotonic

from PIL import Image
from playwright.sync_api import sync_playwright

from equisymbol import glyph_table
from equisymbol.visual_dialogue import ink, print_run, reading
from radial.ilm.tokens import vocabulary
from radial.stream_folio import png


BASE = Path("evidence/stream-v1")
DOC = BASE / "sightline/article.png"
A = BASE / "reading-table/q00/notice.png"
B = BASE / "reading-table/q04/notice.png"
CELL = "In the upper table, in the row Action, what is the number under Chinese? Reply with just the number."
TOTAL = "How many requests did the authors prepare? Write just the number."
MS = "In the lower table, what is the cost in ms for Pictures first? Give only the number."
DOOR = "周六要进馆还书，应该走哪个门？只写门名。"
SAY = "Translate into Chinese: The meeting has moved from Monday to Thursday at 3 pm."
DRAW = "Quote the bronze inscription of 馬 first, then its oracle-bone form, in this order."


def sha(b):
    return sha256(b).hexdigest()


def input_kind(kind, text):
    if kind == "tokens":
        return "in.json", json.dumps(
            dict(vocabulary="native", ids=vocabulary().encode(text))
        ).encode()
    if kind == "glyphs":
        return "in.eqg", reading.take(text).assets()["glyphs.eqg"]
    if kind == "image":
        return "in.png", png(ink.snapshot(text, serif=True, damage=7))
    raise ValueError(kind)


def act(p, folder):
    raw = {}
    errors = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    get = p.locator

    def wait():
        get("#reset:enabled").wait_for()
        assert not errors, errors
        if message := get("#notice").inner_text():
            raise ValueError(message)

    def reset():
        get("#reset:enabled").click()
        wait()
        assert not get("#sheet").is_visible()

    def upload(path):
        get("#file").set_input_files(str(path.resolve()))
        wait()
        get(".ink-views summary").wait_for()
        if (
            not get(".ink-views").get_attribute("open")
            and not get("#layer-complete").is_visible()
        ):
            get(".ink-views summary").click()
        get('#layer-complete[aria-pressed="true"]:enabled').wait_for()
        assert not get("#notice").inner_text()

    def save(key, path):
        reset()
        upload(path)
        with p.expect_download() as action:
            get("#save_source").click()
        item = folder / (key + ".json")
        action.value.save_as(item)
        wait()
        payload = json.loads(item.read_bytes())
        assert payload["kind"] == "eqg-page" and set(payload) == {"kind", "value"}
        data = glyph_table.upload(payload)
        page = ink.photo(path.read_bytes())
        visible = data.picture()
        spaced = page.tobytes() != visible.tobytes() or page.size != visible.size
        if spaced:
            table = glyph_table.table
            detector = table.page_rhythm.Model.load(table.LAYOUT, table.RHYTHM)
            expected, transform, change = detector.read(page)
            assert change["view"] in {"flow", "added"} and transform is not None
            assert (
                expected.size == visible.size
                and expected.tobytes() == visible.tobytes()
            )
            assert transform.recover(visible).tobytes() == page.tobytes()
        raw[key] = dict(
            sha256=sha(item.read_bytes()),
            input=sha(path.read_bytes()),
            layout=spaced,
            spacing=change["view"] if spaced else "unchanged",
            rgb=ink.visual_hash(visible),
            sizes={k: len(b64decode(v)) for k, v in payload["value"].items()},
        )
        return item

    def ask(
        key,
        question,
        source=None,
        *,
        kind="text",
        view="complete",
        arm="ink",
        mode="ask",
    ):
        job = folder / key
        job.mkdir()
        reset()
        if source is not None:
            upload(source)
            if view != "complete":
                get("#layer-" + view).click()
                wait()
                get("#layer-" + view + '[aria-pressed="true"]:enabled').wait_for()
        get('[data-mode="' + mode + '"]').click()
        if not get("#settings").is_visible():
            get("#options").click()
        get("#arm").select_option(arm)
        get("#limit").fill("96")
        if mode == "illustrate":
            get("#alphabet").check()
        if get("#autobook").is_visible():
            get("#autobook").uncheck()
        if kind == "text":
            get("#query").fill(question)
        else:
            name, request = input_kind(kind, question)
            file = job / name
            file.write_bytes(request)
            get("#qfile").set_input_files(str(file.resolve()))
            wait()
            get("#qattachment").wait_for()
        get("#options").click()
        start = monotonic()
        get("#send:enabled").click()
        wait()
        elapsed = monotonic() - start
        body = p.evaluate("async () => await window.lastReading")
        turn = json.loads(body.strip().splitlines()[-1])
        assert turn["event"] == "done"
        (job / "raw.json").write_text(json.dumps(turn, ensure_ascii=False))
        answer = turn["answer"]
        trace = answer["trace"]
        meta = trace.get("mark_stream")
        assert (source is None) == (meta is None)
        if source is not None:
            assert meta["view"] == view
            if view == "complete":
                assert meta["active_rgb"] == meta["rgb"]
        entry = dict(
            question=question,
            kind=kind,
            view=view,
            arm=answer["arm"],
            elapsed_s=elapsed,
            mode=mode,
            marks=meta,
            stop=answer.get("stop"),
            complete=answer.get("complete"),
            text=answer.get("text"),
            status=answer.get("status"),
            source=source.name if source else None,
        )
        if mode == "illustrate":
            assert trace["alphabet"]["frame"] == "page"
            trace = trace["answer"]
        else:
            assert arm == answer["arm"]
        if "stream" in answer:
            packet = b64decode(answer["stream"])
            output = reading.opaque(packet)
            assert output.fingerprint == answer["hash"]
            pixels = b64decode(answer["png"])
            with Image.open(BytesIO(pixels)) as display:
                assert print_run.recover(display, trace["boxes"]) == output
            (job / "answer.eqg").write_bytes(packet)
            (job / "answer.png").write_bytes(pixels)
            entry.update(packet=sha(packet), png=sha(pixels), cells=len(output))
        if "drawings" in answer:
            rawmark = b64decode(answer["drawings"])
            (job / "selections.eqg").write_bytes(rawmark)
            entry.update(drawings=sha(rawmark), selected=len(reading.opaque(rawmark)))
        p.screenshot(path=str(job / "screen.png"), full_page=True)
        (job / "result.json").write_text(
            json.dumps(entry, ensure_ascii=False, indent=2)
        )
        print(key, answer.get("stop"), entry["text"], round(elapsed, 3), flush=True)
        return entry

    results = {}
    saved = save("article", DOC)
    results["photo"] = ask("photo", CELL, DOC)
    for kind in ("text", "tokens", "glyphs", "image"):
        results[kind] = ask(kind, CELL, saved, kind=kind)
    for view in ("words", "remainder", "strip"):
        results[view] = ask(view, CELL, saved, view=view)
    results["amount"] = ask("amount", TOTAL, saved)
    results["cost"] = ask("cost", MS, saved)
    for code, path in (("east", A), ("west", B)):
        packet = save("door-" + code, path)
        results[code] = ask(code, DOOR, packet)
    results["meeting"] = ask("meeting", SAY, arm="original")
    results["horse"] = ask("horse", DRAW, arm="original", mode="illustrate")
    assert len(results) == 14 and not errors
    for key, item in results.items():
        name = item["source"]
        if name is not None:
            h = "article" if key == "photo" else Path(name).stem
            assert item["marks"]["rgb"] == raw[h]["rgb"]
    (folder / "result.json").write_text(
        json.dumps(
            dict(pages=raw, readings=results, errors=errors),
            ensure_ascii=False,
            indent=2,
        )
    )


def main(path, port="8198"):
    os.umask(0o077)
    out = Path(path)
    out.mkdir(mode=0o700)
    with sync_playwright() as web:
        b = web.chromium.launch(headless=True, args=["--disable-gpu"])
        try:
            p = b.new_page(viewport=dict(width=1390, height=978), locale="en-US")
            p.set_default_timeout(60000)
            p.add_init_script("""(() => {
              const fetch = window.fetch.bind(window);
              window.fetch=async (path,opts) => {
                const response=await fetch(path,opts);
                if (path==="/turn" && JSON.parse(opts.body).op==="write")
                  window.lastReading=response.clone().text();
                return response;
              }
            })();""")
            p.goto("http://127.0.0.1:" + str(int(port)) + "/")
            p.locator("#device.ready").wait_for()
            act(p, out)
        finally:
            b.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
