"""Local, network-isolated exercises of the measured quotation paths."""

import json
from io import BytesIO
from pathlib import Path
import socket
import sys
from threading import Thread
from time import monotonic
from zipfile import ZipFile, ZipInfo
from PIL import Image
import torch
from playwright.sync_api import sync_playwright, expect
from equisymbol import quotes
from equisymbol.quotes.web import Desk
from equisymbol.ink_span.surface import Surface
from equisymbol.visual_dialogue import print_run, reading
from research.ink_span import desk_check as check, study as s
from research.ink_span.study import c

E = c.BASE / "quote-desk"
SPEC = "39567ca48f830d89e413031b0dba007e0949529c729ba826fbd4c6ca0334cb99"
EDITS = [
    ("下午四点", "下午三点", ["三点", "下午三点"], "市图书馆哪一年建成？"),
    ("自然博物馆", "历史博物馆", ["历史博物馆"], "陈老师带了几个学生？"),
    ("昆明", "西安", ["西安"], "研究小组有多少成员？"),
    ("郵局對面", "公園旁邊", ["公園旁邊"], "李先生幾歲？"),
]
CLIENT = Path("equisymbol/quotes")
PARTS = ["__init__.py", "__main__.py", "desk.html", "desk.css", "desk.js", "web.py"]


def inspect_reply(response, stamp):
    files = check.output(response)
    mask, info = check.validate(files)
    assert info["model"] == stamp and response["status"] == info["status"]
    complete = info["status"] == "complete"
    assert all((k in files) == complete for k in ("answer.eqg", "answer.png"))
    if complete:
        with Image.open(BytesIO(files["answer.png"])) as screen:
            assert print_run.recover(screen, info["places"]) == reading.opaque(
                files["answer.eqg"]
            )
    return files, info, mask


def exercise(url, app, stamp, work):
    context = app.new_context(
        viewport=dict(width=1290, height=875), locale="zh-CN", accept_downloads=True
    )
    context.route(
        "**/*", lambda r: r.continue_() if r.request.url.startswith(url) else r.abort()
    )
    p = context.new_page()
    errors = []
    p.set_default_timeout(30000)
    p.on("pageerror", lambda x: errors.append(str(x)))
    p.goto(url)
    expect(p.locator("#send")).to_be_enabled()
    assert p.evaluate("released") == stamp
    archive = work / "responses.zip"
    rows = []
    snapshots = {}
    replayed = False

    def save(screen):
        f = work / (screen + ".png")
        p.screenshot(path=f, full_page=True)
        snapshots[f.name] = c.sha(f)
        assert p.evaluate("document.documentElement.scrollWidth <= window.innerWidth")

    def send(code):
        with p.expect_response(url + "read") as res:
            p.click("#send")
        assert res.value.ok
        p.locator("#send:enabled").wait_for(state="visible")
        record = res.value.json()
        files, info, ink = inspect_reply(record, stamp)
        assert not errors
        assert p.locator("#reply").is_visible() == (record["status"] == "complete")
        assert p.locator("#paper").is_visible()
        assert p.locator("#notice").is_visible() == (not info["span"])
        if record["status"] == "empty":
            assert "摘录" in p.inner_text("#message") or "withheld" in p.inner_text(
                "#message"
            )
        for name, raw in files.items():
            z.writestr(ZipInfo(code + "/" + name), raw)
        row = dict(
            key=code,
            status=record["status"],
            span=info["span"],
            ms=record["ms"],
            hashes={k: c.digest(v) for k, v in files.items()},
        )
        if "answer.eqg" in files:
            for j, kind in (("#savePNG", "png"), ("#saveEQG", "eqg")):
                with p.expect_download() as download:
                    p.click(j)
                assert download.value.path().read_bytes() == files["answer." + kind]
        rows.append(row)
        return files, ink, row

    with ZipFile(archive, "x") as z:
        for k, (old, new, accepted, missing) in enumerate(EDITS):
            p.click("#example")
            original = p.input_value("#passage")
            first = p.input_value("#ask")
            assert original.count(old) == 1
            for kind in ("first", "second", "edit", "missing"):
                if kind == "first":
                    good = check.LABELS[k][0]
                elif kind == "second":
                    p.click("#other")
                    good = check.LABELS[k][1]
                elif kind == "edit":
                    p.fill("#passage", original.replace(old, new))
                    p.fill("#ask", first)
                    good = accepted
                else:
                    p.fill("#passage", original)
                    p.fill("#ask", missing)
                    good = ()
                passage = p.input_value("#passage")
                q = p.input_value("#ask")
                files, mask, row = send(f"{k}-{kind}")
                row["quote"], correct = check.grade(mask, passage, good)
                row.update(
                    correct=bool(correct) if good else row["status"] == "empty",
                    page=k,
                    kind=kind,
                )
                assert c.digest(Surface.typed(passage).picture.tobytes()) == c.digest(
                    check.ink.photo(files["source.png"]).tobytes()
                )
                if k == 0 and kind == "first":
                    anchor = files, q, passage
                    save("original")
                    p.click("#overlay")
                    p.set_viewport_size(dict(width=390, height=844))
                    save("mobile")
                    p.set_viewport_size(dict(width=1290, height=875))
                    p.click("#overlay")
                if k == 0 and kind == "missing":
                    save("missing")
                if not replayed and row["status"] == "complete":
                    p.click("#repeat")
                    p.fill("#ask", q)
                    previous, _, _ = send("replay")
                    assert (
                        check.ink.photo(previous["source.png"]).tobytes()
                        == Surface.glyphs(files["answer.eqg"]).picture.tobytes()
                    )
                    replayed = True
                    # Restore the same visible example and question toggle.
                    p.reload()
                    expect(p.locator("#send")).to_be_enabled()
                    for _ in range(k + 1):
                        p.click("#example")
        assert replayed
        base, q, text = anchor
        p.goto(url + "?lang=en")
        expect(p.locator("#send")).to_be_enabled()
        for mode, ext, mime in (
            ("tokens", "json", "application/json"),
            ("photo", "png", "image/png"),
            ("glyphs", "eqg", "application/octet-stream"),
        ):
            for key, src in (("p", text), ("q", q)):
                body = check.flavors(src)[mode]
                if mode == "tokens":
                    body = json.dumps(list(map(int, body))).encode()
                p.set_input_files(
                    "#" + key + "File",
                    dict(name=key + "." + ext, mimeType=mime, buffer=body),
                )
                expect(
                    p.locator("#" + ("passage" if key == "p" else "ask") + "File")
                ).to_be_visible()
            body, _, _ = send(mode)
            for item in ("source.png", "question.png", "answer.png", "answer.eqg"):
                assert body.get(item) == base.get(item), item
            if mode == "photo":
                save("photo")
        assert not errors
        context.close()
    assert len(rows) == 20
    counts = {
        key: sum(x["correct"] for x in rows if x.get("kind") == key)
        for key in ("first", "second", "edit", "missing")
    }
    return dict(
        calls=len(rows),
        counts=counts,
        results=rows,
        screens=snapshots,
        packets=c.sha(archive),
        replayed=replayed,
    )


def main(route, pin):
    assert quotes.PINS[route] == pin
    c.check(E / "protocol.md", SPEC)
    assert route in ("whole", "empty")
    file = E / (route + ".json")
    assert not file.exists()
    work = E / route
    work.mkdir(exist_ok=False)
    paths = [CLIENT / p for p in PARTS]
    paths.extend(
        s.S / y
        for y in ["desk.py", "surface.py", "camera.py", "answer.py", "__main__.py"]
    )
    t, b = s.begin(
        "quotes-" + route,
        E / "protocol.md",
        "research/quote_desk/check.py",
        "equisymbol/empty_interval.py",
        s.R / "desk_check.py",
        *paths,
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tic = monotonic()
    net, stamp = quotes.restore(route, study=True)
    load = monotonic() - tic
    if stamp["experimental"]:
        try:
            quotes.provenance(route)
        except ValueError as e:
            assert "--study" in str(e)
        else:
            raise AssertionError
    with Desk(net, stamp, 0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as driver:
                app = driver.chromium.launch(
                    headless=True,
                    args=[
                        "--disable-gpu",
                        "--disable-dev-shm-usage",
                        "--disable-background-networking",
                    ],
                )
                try:
                    measure = exercise("http://" + server.host + "/", app, stamp, work)
                finally:
                    app.close()
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()
    with socket.socket() as sock:
        assert sock.connect_ex(("127.0.0.1", server.server_port)) != 0
    c.verify(b)
    print(measure["counts"], flush=True)
    print(
        route,
        c.save(
            file,
            dict(
                stage=route,
                bindings=b,
                cost=c.cost(t),
                model=stamp,
                load_s=load,
                **measure,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
