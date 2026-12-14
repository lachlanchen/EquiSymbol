"""Exercise the unmodified release file in a disposable, disconnected tab."""

from __future__ import annotations

from base64 import b64decode, b64encode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import time

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

from radial import build_pocket
from radial.stream_codec import StreamCodec
from radial.stream_folio import Folio, Glyph, png
from radial.stream_edges import Edges

PUBLIC = Path("evidence/stream-v1/page-encoder/glance/offline")
LOCAL = Path(".local/stream-v1/page-encoder/glance/offline")
PLAN = "bfa3297680d41bd60bb87a69342fc6708ceddf0d20913768d5b99f79e9165a07"


def sha(x):
    return sha256(x.read_bytes() if isinstance(x, Path) else x).hexdigest()


def font_photo():
    paper = Image.new("RGB", (704, 112), "white")
    f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", 26)
    draw = ImageDraw.Draw(paper)
    draw.text((16, 12), "The Earth orbits the Sun.", font=f, fill="#182823")
    draw.text((16, 57), "The Moon orbits the Earth.", font=f, fill="#182823")
    return png(paper)


def capture(p, folder, entry):
    checks = []
    screenshots = {}
    codec = StreamCodec.load(build_pocket.VOCAB)

    def wait():
        p.wait_for_function(
            '()=>document.body.dataset.complete||document.getElementById("warning").textContent.length'
        )
        assert p.locator("#warning").is_hidden(), p.locator("#warning").text_content()
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth") or p.evaluate(
            "document.documentElement.scrollWidth<=innerWidth + 1"
        )
        assert p.locator("#answer canvas").count() >= 1

    def snap(tag):
        wait()
        p.evaluate("document.fonts.ready.then(()=>true)")
        path = folder / (tag + ".png")
        p.mouse.move(2, 2)
        p.screenshot(path=path, full_page=True, animations="disabled")
        screenshots[path.name] = sha(path)

    def take(id):
        p.evaluate("window.got=null;window.tracking=true")
        more = id == "saveAddress" and not p.evaluate('document.getElementById("detail").open')
        if more:
            p.click("#detail summary")
        p.locator("#" + id).click()
        if more:
            p.click("#detail summary")
        p.wait_for_function("()=>window.got")
        return b64decode(p.evaluate("window.got"), validate=True)

    def grab(tag, ref=None, anon=False):
        wait()
        address = take("saveAddress")
        edges, errors = Edges.receive(address)
        assert not any(errors)
        answer = take("saveFrame")
        frame = take("saveSource")
        page = Folio.read(frame)
        selected = Folio.read(answer)
        assert selected == edges.subset(page)
        raw = Image.open(BytesIO(take("saveStrip"))).convert("RGBA")
        w = sum(x.width for x in selected.cells)
        h = max(x.height for x in selected.cells)
        ideal = Image.new("RGBA", (w, h), "white")
        i = 0
        for g in selected.cells:
            ideal.paste(g.original(), (i, (h - g.height) // 2))
            i += g.width
        assert raw.size == ideal.size and raw.tobytes() == ideal.tobytes()
        active = p.locator("#pstrip .picked").evaluate_all("(e)=>e.map(b=>Number(b.dataset.cell))")
        assert active == list(range(edges.left, edges.left + edges.length))
        can = p.locator("#saveText").is_enabled()
        words = None
        if can:
            data = json.loads(p.locator("#projection").text_content())
            words = data["text"]
            assert codec.decode(data["ids"]) == words and list(words.encode()) == data["utf8"]
        if anon:
            assert not can
        rec = dict(
            test=tag,
            start=edges.left,
            length=edges.length,
            reading=words,
            page=page.fingerprint,
            answer=selected.fingerprint,
            packet=sha(address),
            cells=len(page),
            question=p.locator("#qstrip canvas").count(),
            displayed=p.locator("#latency").text_content(),
        )
        if ref is not None:
            assert page == ref
        checks.append(rec)
        return page, edges

    def upload(side, name, payload):
        old = p.evaluate("document.body.dataset.complete || null")
        p.locator("#" + side + "File").set_input_files(
            dict(name=name, buffer=payload, mimeType="image/png")
        )
        p.wait_for_function(
            'old=>(document.body.dataset.complete&&document.body.dataset.complete!==old)||document.getElementById("warning").textContent.length',
            arg=old,
        )

    # Capture only the bytes that the download link would write. Never send
    # the files to another browser or start a second browser process.
    p.add_init_script("""
    (()=>{ const click=HTMLAnchorElement.prototype.click;
       const create=URL.createObjectURL.bind(URL);const data=new Map();
       URL.createObjectURL=file=>{const k=create(file);data.set(k,file);return k;};
       HTMLAnchorElement.prototype.click=function(){
         if(!this.download||!window.tracking)return click.call(this);
         const f=data.get(this.href);const reader=new FileReader();
         reader.onload=()=>window.got=reader.result.split(",")[1];
         window.tracking=false;reader.readAsDataURL(f);
       };
    })()
    """)
    start = time.perf_counter()
    p.goto(entry.resolve().as_uri())
    wait()
    cold = time.perf_counter() - start
    assert p.evaluate("navigator.onLine") is False
    snap("zh")
    grab("Chinese album")
    p.click("#swap")
    grab("Chinese exchange")
    p.click("#story")
    p.click("#language")
    snap("en")
    english, location = grab("English album")
    q = p.locator("#q").input_value()
    s = p.locator("#p").input_value()
    p.click("#swap")
    grab("English exchange")
    p.click("#story")
    p.click("#type")
    p.keyboard.press("Escape")
    p.select_option("#type", "sans")
    grab("Second face")
    p.select_option("#type", "serif")
    for tag in ("native", "utf8", "bytes"):
        for key, text in (("q", q), ("p", s)):
            p.select_option("#" + key + "Kind", tag)
            codes = (
                codec.encode(text)
                if tag == "native"
                else list(text.encode())
                if tag == "utf8"
                else [b64encode(text.encode()[i : i + 1]).decode() for i in range(len(text.encode()))]
            )
            p.fill("#" + key, json.dumps(codes))
        p.click("#run")
        _, again = grab(tag, english)
        assert location == again
    p.click("#story")
    p.locator(f'#pstrip button[data-cell="{location.left}"]').click()
    rect = p.locator("#sketch").bounding_box()
    for i, (x, y) in enumerate(
        ((0.3, 0.13), (0.32, 0.76), (0.8, 0.5), (0.57, 0.8), (0.6, 0.27), (0.16, 0.49))
    ):
        p.mouse.move(rect["x"] + rect["width"] * x, rect["y"] + rect["height"] * y, steps=3)
        if i == 0:
            p.mouse.down()
    p.mouse.up()
    p.click("#replace")
    edited, where = grab("Drawn replacement")
    assert len(edited) == len(english)
    assert [j for j, (a, b) in enumerate(zip(edited.cells, english.cells, strict=True)) if a != b] == [
        location.left
    ]
    uses_drawing = where.left <= location.left < where.left + where.length
    assert uses_drawing == (checks[-1]["reading"] is None)
    snap("draw")
    p.click("#undo")
    grab("Undone", english)
    # An unlabelled series with no unique text surrogate. Exercise PNG
    # filtering, transparent RGB and an entirely unseen single answer.
    g = Image.new("RGBA", (29, 37), (38, 28, 161, 0))
    d = ImageDraw.Draw(g)
    d.ellipse((3, 5, 24, 26), outline=(0, 110, 100, 255), width=2)
    d.line((18, 3, 12, 26, 24, 33), fill=(83, 38, 33, 222), width=3)
    private = Glyph.from_image(g)
    upload("p", "selection.png", edited.framed())
    _, played = grab("Anonymized page", edited, True)
    assert played == where
    upload("p", "invented.png", Folio((private,)).framed())
    grab("Singleton transport", Folio((private,)), True)
    upload("q", "query.png", Folio((private,)).framed())
    grab("Both fields are images", Folio((private,)), True)
    p.click("#pstrip button.tile")
    p.click("#replaceImage")
    p.locator("#replacement").set_input_files(dict(name="unit.png", mimeType="image/png", buffer=png(g)))
    p.click("#insert")
    grab("Insertion", Folio((private, private)), True)
    p.click("#orbit")
    grab("Orbit")
    photograph = font_photo()
    upload("p", "orbit.png", photograph)
    shot, _ = grab("Unsegmented page", anon=True)
    assert len(shot) > 2
    snap("photo")
    p.select_option("#pKind", "mark")
    image, _ = grab("One page as one picture", anon=True)
    assert len(image) == 1 and max(image.cells[0].width, image.cells[0].height) == 128
    p.click("#story")
    p.click('#pstrip button[data-cell="0"]')
    p.click("#after")
    grab("Move later", english.take([1, 0, *range(2, len(english))]))
    p.click('#pstrip button[data-cell="0"]')
    p.click("#remove")
    grab("Remove", english.take([0, *range(2, len(english))]))
    p.click("#orbit")
    p.locator("#p").fill("M" * 960)
    p.click("#run")
    assert p.locator("#warning").is_visible() and p.locator("#saveStrip").is_disabled()
    p.select_option("#pKind", "native")
    p.locator("#p").fill("[16368]")
    p.click("#run")
    assert p.locator("#warning").is_visible() and p.locator("#answer canvas").count() == 0
    p.select_option("#pKind", "plain")
    p.fill("#p", "x" * 959)
    p.fill("#q", "x")
    p.click("#run")
    wait()
    full = p.locator("#pstrip button").count()
    assert full == 959
    p.click("#orbit")
    p.set_viewport_size(dict(width=390, height=844))
    snap("narrow")
    p.set_viewport_size(dict(width=1360, height=940))
    p.click("#detail summary")
    p.click("#story")
    p.evaluate("window.scrollTo(0,0)")
    assert p.locator("#fields canvas").count() == len(q) + len(s)
    snap("code")
    times = []
    for _ in range(12):
        times.append(
            p.evaluate(
                "()=>{const s=performance.now();document.getElementById('run').click();return performance.now()-s}"
            )
        )
    return dict(
        checks=checks,
        selected_drawing=uses_drawing,
        first_ms=1000 * cold,
        redisplay_ms=times,
        boundary=full + 1,
        screenshots=screenshots,
        photo=sha(photograph),
    )


def main(name, pin, mode):
    assert __debug__ and mode in ("trial", "release") and sha(PUBLIC / "protocol.md") == PLAN
    raw, manifest = build_pocket.build()
    entry = Path(name)
    assert sha(entry) == pin == sha(raw)
    home = LOCAL / ("tab-" + mode + "-" + str(time.time_ns()))
    home.mkdir(parents=True)
    print(home, flush=True)
    requests = []
    issues = []
    with sync_playwright() as t:
        browser = t.chromium.connect_over_cdp("http://127.0.0.1:9478")
        context = browser.new_context(
            accept_downloads=False, offline=True, viewport=dict(width=1360, height=940)
        )
        try:
            p = context.new_page()
            p.set_default_timeout(7000)
            p.on("pageerror", lambda e: issues.append(str(e)))
            p.on("request", lambda r: requests.append(r.url.split(":", 1)[0]))
            version = browser.version
            try:
                data = capture(p, home, entry)
            except BaseException:
                print(
                    "UI:",
                    p.locator("#warning").text_content(),
                    p.locator("#status").text_content(),
                    issues,
                    flush=True,
                )
                p.screenshot(path=home / "error.png")
                raise
        finally:
            context.close()
    assert not issues and requests == ["file"] + ["blob"] * 4, (issues, requests)
    result = {
        **data,
        "release": manifest,
        "protocol": PLAN,
        "checker": sha(Path(__file__)),
        "browser": version,
        "requests": requests,
        "offline": True,
    }
    if mode == "release":
        assert not (PUBLIC / "browser.json").exists()
        dest = PUBLIC
        for f, pin in data["screenshots"].items():
            raw = (home / f).read_bytes()
            assert sha(raw) == pin
            with (dest / f).open("xb") as out:
                out.write(raw)
    else:
        dest = home
    path = dest / "browser.json"
    with path.open("x") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(sha(path), len(data["checks"]), data["selected_drawing"], data["first_ms"])


if __name__ == "__main__":
    main(*sys.argv[1:])
