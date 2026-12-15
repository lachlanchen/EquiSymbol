"""Exercise the actual hosted and portable readers, including real file downloads."""

import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import time

from PIL import Image
from playwright.sync_api import sync_playwright

from radial import build_book, build_pocket
from radial.stream_codec import StreamCodec
from radial.stream_folio import Folio, Glyph, png
from radial.stream_ink_sheet import unpack, sheet
from radial.stream_scroll import Address

PLAN = "350e83669c092a309c16eaab8a77d84f0f3fab5cd7e17b7067f1f9a8b080df7c"
PUB = Path("evidence/stream-v1/page-encoder/scroll/book/")
HOME = Path(".local/stream-v1/page-encoder/scroll/book/")


def sha(data):
    return sha256(data.read_bytes() if isinstance(data, Path) else data).hexdigest()


def run(p, d, source, preview):
    codec = StreamCodec.load(build_pocket.VOCAB)
    loc = p.locator

    def wait(allow=False):
        loc("body:not(.busy)").wait_for(state="visible")
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
        assert loc("#state").text_content() in ("Offline", "已离线")
        if not allow:
            assert loc("#error").is_hidden(), loc("#error").text_content()

    def click(name):
        loc("#" + name).click()
        wait()

    screens = {}
    shots = d / "screens"
    shots.mkdir()

    def shot(name):
        wait()
        path = shots / (name + ".png")
        assert name + ".png" not in screens
        p.mouse.move(4, 4)
        p.evaluate("document.fonts.ready.then(()=>true)")
        p.screenshot(path=path, full_page=True, animations="disabled")
        screens[path.name] = sha(path)

    def upload(name, fname, data, mime="image/png", allow=False):
        loc("#" + name).set_input_files(dict(name=fname, buffer=data, mimeType=mime))
        wait(allow)

    def take(name):
        if name in {"saveWord", "saveTokens"} and not loc("#record").evaluate("el=>el.open"):
            loc("#record summary").click()
        with p.expect_download() as download:
            click(name)
        file = download.value
        path = d / "temporary.download"
        file.save_as(path)
        raw = path.read_bytes()
        path.unlink()
        file.delete()
        return raw

    results = {}
    sources = {}

    def grab(tag, text=None, anonymous=False):
        wait()
        print(tag, loc("#selected").text_content(), flush=True)
        start = time.perf_counter()
        packet = take("saveWord")
        address, errors = Address.receive(packet)
        assert not any(errors) and packet == address.pack()
        record = json.loads(loc("#projection").text_content().split("\n", 1)[1])
        assert address.left == record["start"] and address.length == record["length"]
        original = take("pStore")
        input_ = unpack(original)
        assert address.right <= len(input_)
        target = Folio(input_.cells[address.left : address.right])
        selected = unpack(take("saveInk"))
        frame = take("saveFrame")
        assert target == selected == Folio.read(frame)
        raw = take("saveImage")
        strip = Image.open(BytesIO(raw)).convert("RGBA")
        Y = max(g.height for g in target.cells)
        ideal = Image.new("RGBA", (sum(g.width for g in target.cells), Y), "white")
        x = 0
        for g in target.cells:
            ideal.paste(g.original(), (x, (Y - g.height) // 2))
            x += g.width
        assert ideal.size == strip.size and strip.tobytes() == ideal.tobytes()
        proj = record["projection"]
        if proj is not None:
            assert not anonymous
            data = json.loads(take("saveTokens"))
            assert (
                proj == data
                and codec.decode(data["ids"]) == data["text"]
                and data["utf8"] == list(data["text"].encode())
            )
            assert data["text"] == loc("#label").text_content()
            if text is not None:
                assert len(text) == len(input_) and data["text"] == text[address.left : address.right]
        else:
            assert loc("#saveTokens").is_hidden() and not loc("#label").text_content()
            assert text is None
        nviews = len(record["views"])
        info = dict(
            start=address.left,
            length=address.length,
            serial=packet.hex(),
            input_cells=len(input_),
            views=nviews,
            sha256=dict(source=sha(original), png=sha(raw), address=sha(packet), sheet=sha(frame)),
            answer_text=proj["text"] if proj is not None else None,
            selected_bounds=record["source_rectangles"],
            display=loc("#selected").text_content(),
            candidates=loc("#count").text_content(),
            transfer_seconds=time.perf_counter() - start,
        )
        key = info["sha256"]["source"]
        if key not in sources:
            sources[key] = len(input_)
            (d / (key + ".ink.html")).write_bytes(original)
        for name, b in (("png", raw), ("bin", packet), ("grid.png", frame)):
            (d / (tag + "." + name)).write_bytes(b)
        results[tag] = info
        loc("#record summary").click()
        return info, original, packet, raw

    def entry(x, mode="text", fail=False):
        click("typePage")
        loc("#pKind").select_option(mode)
        loc("#pText").fill(x)
        loc("#pSet").click()
        wait(fail)

    def edit(fname, raw):
        loc("#tiles button.chosen").first.click()
        assert loc("dialog").is_visible()
        upload("cellFile", fname, raw)
        assert not loc("dialog").is_visible()

    t = time.perf_counter()
    p.goto(source.resolve().as_uri() + "?lang=en&sample=english")
    wait()
    cold = time.perf_counter() - t
    shot("typed")
    question = loc("#qText").input_value()
    click("typePage")
    text = loc("#pText").input_value()
    click("pCancel")
    base, original, packet, image = grab("typed", text)
    # Address is external to the network. Replaying a damaged packet should
    # not modify what was selected.
    loc("#record summary").click()
    upload("wordFile", "address.bin", bytes([packet[0] ^ 128]) + packet[1:], "application/octet-stream")
    replay = loc("#replayed").text_content()
    assert replay.endswith("Corrected bits 1") and loc("#compareStrip canvas").count()
    assert take("saveWord") == packet
    upload("wordFile", "short.bin", packet[:-1], "application/octet-stream", True)
    assert loc("#error").is_visible()
    loc("#record summary").click()
    click("run")
    click("plus")
    assert loc("#zoom").text_content() == "145%"
    click("boxes")
    click("locate")
    click("minus")
    click("boxes")
    loc("#jump").fill(str(base["start"] + 1))
    click("seek")
    assert loc("#tiles button.looking.chosen").count() == 1
    loc("#tiles button.chosen").first.click()
    shot("cell")
    click("close")
    the_other = text.replace("Tom", "__").replace("Lee", "Tom").replace("__", "Lee")
    entry(the_other)
    swap, _, _, _ = grab("swap", the_other)
    assert swap["sha256"]["source"] != base["sha256"]["source"]

    def same(got):
        a, o, z, raw = got
        assert (
            a["start"] == base["start"]
            and a["length"] == base["length"]
            and unpack(o) == unpack(original)
            and z == packet
            and raw == image
        )

    loc("#qKind").select_option("native")
    loc("#qText").fill(json.dumps(codec.encode(question)))
    entry(json.dumps(codec.encode(text)), "native")
    same(grab("tokens", text))
    loc("#qKind").select_option("utf8")
    loc("#qText").fill(json.dumps(list(question.encode())))
    entry(
        json.dumps(
            [base64.b64encode(text.encode()[j : j + 3]).decode() for j in range(0, len(text), 3)]
        ),
        "bytes",
    )
    same(grab("bytes", text))
    upload("pFile", "anonymous.ink.html", original, "text/html")
    same(grab("unnamed", anonymous=True))
    # Raw mark with nonwhite RGB in an invisible pixel, supplied as an image.
    mark = Image.new("RGBA", (39, 24), "white")
    for i in range(24):
        mark.putpixel((i + 2, i), (21, 66, 89, 255))
    mark.putpixel((2, 11), (198, 5, 121, 0))
    edit("unknown.png", png(mark))
    edited, after, _, _ = grab("edited", anonymous=True)
    old = unpack(original)
    new = unpack(after)
    i = base["start"]
    assert (
        new.cells[i].rgba == mark.tobytes()
        and old.cells[i] != new.cells[i]
        and new.cells[:i] + new.cells[i + 1 :] == old.cells[:i] + old.cells[i + 1 :]
    )
    click("revert")
    same(grab("reverted", anonymous=True))
    upload("qFile", "question.png", Folio(tuple(old.cells[:5])).framed())
    marked, _, _, _ = grab("framed-query", anonymous=True)
    assert marked["input_cells"] == len(old)
    click("qType")
    loc("#qText").fill(question)
    upload("pFile", "page.png", old.framed())
    same(grab("grid", anonymous=True))
    # Establish that an export whose cells are exclusively drawings has a
    # token-free path and does not premultiply away hidden RGB.
    only = Folio((Glyph.from_image(mark),))
    upload("pFile", "unlisted.ink.html", sheet(only), "text/html")
    pic, _, _, _ = grab("drawing", anonymous=True)
    assert (pic["start"], pic["length"]) == (0, 1)
    click("sky")
    shot("print")
    photo, _, _, _ = grab("lines", anonymous=True)
    assert photo["selected_bounds"] is not None
    click("leaf")
    wait()
    stats = loc("#pStats").text_content()
    assert loc("#credit").is_visible() and not loc("#qText").input_value()
    shot("leaf")
    before = unpack(take("pStore"))
    loc("#tiles button").first.click()
    original_cell = take("rawCell")
    tile = Image.open(BytesIO(original_cell)).convert("RGBA")
    view = before.cells[0]
    assert tile.width >= view.width and tile.height >= view.height
    if tile.size == (view.width, view.height):
        assert tile.tobytes() == view.rgba
    click("useCell")
    photo, o, _, _ = grab("leaf-query", anonymous=True)
    assert before == unpack(o)
    if preview:
        assert photo["input_cells"] == 1
    if not preview:
        loc("#strategy").select_option("projection")
        wait()
        again = unpack(take("pStore"))
        assert len(again) == 1
        loc("#strategy").select_option("auto")
        wait()
        assert unpack(take("pStore")) == before
    click("chinese")
    click("lang")
    shot("han")
    grab("chinese")
    p.set_viewport_size(dict(width=390, height=815))
    shot("mobile")
    p.set_viewport_size(dict(width=1368, height=1010))
    click("lang")
    click("english")
    entry(text * 12)
    click("locate")
    long, carrier, long_addr, _ = grab("long", text * 12)
    assert long["input_cells"] == 12 * len(text) > 960 and long["views"] >= 2
    upload("pFile", "long.ink.html", carrier, "text/html")
    assert take("saveWord") == long_addr
    stretched = Folio(old.cells * 58)
    upload("pFile", "scroll.ink.html", sheet(stretched), "text/html")
    book, whole, _, _ = grab("book", anonymous=True)
    assert (
        len(stretched) == book["input_cells"] > 8000 and book["views"] > 8 and unpack(whole) == stretched
    )
    loc("#jump").fill(str(len(stretched)))
    click("seek")
    assert loc("#tiles button.looking").get_attribute("title") == "Cell " + str(len(stretched))
    loc("#qText").fill("中" * 577)
    loc("#run").click()
    wait(True)
    assert loc("#error").is_visible() and loc("#saveImage").is_disabled()
    click("english")
    # The graphics pad is a user input. Use ordinary pointer events.
    loc("#tiles button.chosen").first.click()
    b = loc("#pad").bounding_box()
    p.mouse.move(b["x"] + 16, b["y"] + 19)
    p.mouse.down()
    p.mouse.move(b["x"] + 94, b["y"] + 98, steps=6)
    p.mouse.up()
    shot("pen")
    click("replace")
    hand, changed, _, _ = grab("pen")
    assert unpack(changed).cells[i].rgba != old.cells[i].rgba
    click("revert")
    assert take("saveWord") == packet
    return dict(
        rows=results,
        screens=screens,
        distinct_sources=len(sources),
        first_s=cold,
        corrected=replay,
        leaf=dict(
            cuts=stats,
            cell_size=tile.size,
            model_size=[view.width, view.height],
            raw_sha=sha(original_cell),
        ),
        checks=[
            "article view",
            "full leaf",
            "mobile overflow",
            "same pixels for tokens",
            "untagged page replay",
            "exact strip and frame",
            "alpha",
            "pad and undo",
            "long address",
            "fail closed on 577",
            "single damaged bit",
            "truncated file refused",
        ],
    )


def portable(browser, online, offline, d):
    # Fulfil only these two public files in memory. No DNS or site writes.
    ctx = browser.new_context(accept_downloads=True, offline=True)
    site = "https://book.invalid/"
    hits = []
    try:
        p = ctx.new_page()

        def fill(route):
            url = route.request.url
            hits.append(url)
            if url == site + "book.html":
                body = online
            elif url == site + "reader.html":
                body = Path("docs/reader.html").read_bytes()
            else:
                route.abort()
                return
            route.fulfill(status=200, content_type="text/html;charset=utf-8", body=body)

        ctx.route("**/*", fill)
        p.set_default_timeout(9000)
        p.goto(site + "book.html")
        p.locator("body:not(.busy)").wait_for(state="visible")
        assert p.locator("#error").is_hidden(), p.locator("#error").text_content()
        with p.expect_download() as event:
            p.locator("#portable").click()
        result = event.value
        path = d / result.suggested_filename
        result.save_as(path)
        result.delete()
        assert path.read_bytes() == offline
        assert hits == [site + "book.html", site + "reader.html", site + "book.html"], hits
        return path, hits
    finally:
        ctx.close()


def main(mode):
    assert __debug__ and sha(PUB / "design.md") == PLAN
    start = time.perf_counter()
    preview = mode == "preview"
    assert mode in {"check", "preview", "release"}
    online = build_book.build(preview=preview)
    offline = build_book.build(preview=preview, offline=True)
    if mode == "release":
        assert sha(Path("docs/book.html")) == sha(online)
        assert not (PUB / "browser.json").exists()
    d = HOME / (mode + "-tab-" + str(time.time_ns()))
    d.mkdir(parents=True)
    print(d, flush=True)
    with sync_playwright() as t:
        b = t.chromium.connect_over_cdp("http://127.0.0.1:9478")
        version = b.version
        source, hits = portable(b, online, offline, d)
        c = b.new_context(accept_downloads=True, offline=True, viewport=dict(width=1368, height=1010))
        errors = []
        urls = []
        try:
            p = c.new_page()
            p.set_default_timeout(12500)
            p.on("pageerror", lambda e: errors.append(str(e)))
            p.on("request", lambda r: urls.append(r.url.split(":", 1)[0]))
            try:
                report = run(p, d, source, preview)
            except BaseException:
                print("Failure", p.locator("#error").text_content(), errors, flush=True)
                p.screenshot(path=d / "problem.png")
                raise
        finally:
            c.close()
    assert {f.name: sha(f) for f in (d / "screens").iterdir()} == report["screens"]
    assert urls == ["file"] and not errors, (urls, errors)
    report.update(
        schema="equibook/browser/1",
        preview=preview,
        sha256=sha(offline),
        online_sha256=sha(online),
        model_file_sha256=build_book.READER,
        leaf_jpeg=build_book.LEAF,
        phase_fit=build_book.FIT,
        offline_requests=urls,
        simulated_host=hits,
        version=version,
        elapsed=time.perf_counter() - start,
        design=PLAN,
        checker=sha(Path(__file__)),
    )
    doc = (
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    (d / "browser.json").write_bytes(doc)
    if mode == "release":
        (PUB / "browser.json").write_bytes(doc)
    print(len(report["rows"]), sha(doc), report["elapsed"])


if __name__ == "__main__":
    main(sys.argv[1])
