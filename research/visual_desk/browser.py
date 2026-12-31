"""Compare the live desk to the independent foreground CLI. Retain only public examples."""

from __future__ import annotations
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import textwrap
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

from radial.stream_folio import Glyph, Folio, png
from radial.ilm.tokens import lexicon, Pieces
from equisymbol.visible_reply import Carrier

URL = "http://127.0.0.1:8269"
E = Path("evidence/stream-v1")
TARGET = E / "visual-desk"
EXAMPLE = E / "marked-evidence/example"
HOME = Path(".local/stream-v1")
ROOT = HOME / "visual-desk"
PINS = [
    "c1b9e00fcbbfbe9d34ceda1bb5cd0525334e5abeca222ce95c56b0a776e0d28c",
    "8a91f143321572342711621480792d89ef3aeec095b274f23d8375aa91640760",
]
PRACTICE = "38d4e373701af13a8b532df1ad426dad93de029e0b0f469aa11a88f6d0defdb0"
SCRIPT = "How many errors became correct?"
FILES = (
    [
        Path(f)
        for f in "equisymbol/day/visual.py equisymbol/day/workbook.py equisymbol/day/workbook_models.py tools/ilm-glyphs tests/test_visual_desk.py equisymbol/day/static/lens.html equisymbol/day/static/lens.css equisymbol/day/static/lens.js".split()
    ]
    + [
        Path("research/visual_desk/browser.py"),
        Path("tools/ilm-study"),
        TARGET / "protocol.md",
    ]
    + [Path("equisymbol/day", f + ".py") for f in ("server", "papers", "desk", "boot")]
)


def sha(x):
    return sha256(x if isinstance(x, bytes) else x.read_bytes()).hexdigest()


def unpack(result):
    blobs = {
        pin: base64.b64decode(data, validate=True)
        for pin, data in result["blobs"].items()
    }
    assert all(pin == sha(b) for pin, b in blobs.items())
    ink = {}
    for k, entry in result["strips"].items():
        binary = blobs[entry["packet"]]
        carrier = Carrier.receive(lexicon(), binary)
        assert carrier.corrections == 0
        cells = carrier.ink.cells
        assert len(cells) == len(entry["boxes"]) == entry["marks"]
        with Image.open(BytesIO(blobs[entry["png"]])) as src:
            assert src.format == "PNG"
            im = src.convert("RGBA")
            for (x, y, a, b), glyph in zip(entry["boxes"], cells, strict=True):
                assert 0 <= x < a <= im.width and 0 <= y < b <= im.height
                assert (glyph.width, glyph.height) == (a - x, b - y)
                assert glyph.rgba == im.crop((x, y, a, b)).tobytes()
        assert entry["unidentified"] == len(carrier.unidentified)
        if entry["unidentified"]:
            assert entry["text"] is entry["addresses"] is None
        else:
            assert entry["text"] == Pieces.native(entry["addresses"]).text
        if entry.get("framed"):
            assert Folio.read(blobs[entry["framed"]]) == carrier.ink
        ink[k] = carrier.ink
    for spot in result.get("locations", []):
        i, j = spot["start"], spot["stop"]
        assert 0 <= i < j <= len(ink["page"])
        if spot["kind"] == "quote":
            assert Folio(ink["page"].cells[i:j]) == ink.get("original", ink["answer"])
    if "view" in ink:
        assert result["changed"] == [
            i
            for i, (a, b) in enumerate(
                zip(ink["page"].cells, ink["view"].cells, strict=True)
            )
            if a != b
        ]
    elif "changed" in result:
        assert not result["changed"]
    return blobs, ink


def pictured(text):
    """Render the unaltered project note in a proportional font without metadata."""
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 23)
    lines = textwrap.wrap(text, width=73)
    rows = [round(font.getlength(q)) for q in lines]
    img = Image.new("RGB", (max(rows) + 54, 34 * len(rows) + 34), "white")
    draw = ImageDraw.Draw(img)
    for j, line in enumerate(lines):
        draw.text((26, 14 + 34 * j), line, font=font, fill="black")
    return png(img)


def anonymous(page, i):
    cells = list(page.cells)
    old = cells[i]
    raw = bytearray(old.rgba)
    raw[:4] = bytes((134, 79, 105, 255))
    cells[i] = Glyph(old.width, old.height, bytes(raw))
    packet = Carrier.make(lexicon(), Folio(tuple(cells)))
    assert len(packet.unidentified) == 1 and packet.unidentified[0][0] == i
    return packet


def information(pid):
    root = Path("/proc") / str(int(pid))
    owner = Path("/sys/fs/cgroup") / (root / "cgroup").read_text().split("::")[
        -1
    ].strip().lstrip("/")
    assert root.exists() and (root / "cwd").resolve() == Path.cwd()
    files = {
        k: int((owner / k).read_text())
        for k in ("memory.peak", "memory.max", "memory.swap.max", "memory.swap.current")
    }
    assert files["memory.swap.max"] == files["memory.swap.current"] == 0
    assert len((owner / "cgroup.procs").read_text().split()) <= 3
    return dict(pid=int(pid), **files)


def sample_cases(folder):
    r = json.loads((folder / "read.json").read_text())
    assert len(r["turns"]) == 2 and sha(folder / "page.eqg") == PRACTICE
    for i, p in enumerate(PINS):
        prior = folder / ("%03d" % (i + 1))
        assert sha(prior / "answer.eqg") == p == r["turns"][i]["answer"]["packet"]
        for name in ("answer", "question"):
            for ext in ("png", "eqg"):
                assert (prior / (name + "." + ext)).read_bytes() == (
                    EXAMPLE / prior.name / (name + "." + ext)
                ).read_bytes()
    return r


class Probe:
    def __init__(self, browser, writer, phone=False):
        self.writer = writer
        self.phone = phone
        size = (390, 844) if phone else (1410, 1040)
        tab = self.tab = browser.new_page(
            viewport=dict(zip(("width", "height"), size)),
            locale="en",
            accept_downloads=True,
            is_mobile=phone,
            has_touch=phone,
        )
        self.errors = []
        tab.set_default_timeout(60000)
        tab.on("pageerror", lambda e: self.errors.append(str(e)))
        tab.on(
            "console",
            lambda m: self.errors.append(m.text)
            if m.type == "error" and "status of" not in m.text
            else None,
        )
        tab.route(
            "**/*",
            lambda r: r.continue_()
            if r.request.url.startswith(URL + "/")
            else r.abort(),
        )
        # Chromium can evict completed streams before CDP getResponseBody.
        # Inspect a clone in the browser and leave the UI's stream untouched.
        tab.add_init_script("""(() => {
            const original = window.fetch;
            window.fetch = function(...args) {
                const request = args[0];
                const url = new URL(request.url || request, location.href);
                const response = original.apply(this, args);
                if (url.origin === location.origin && url.pathname === '/answer') {
                    window.__deskRead = response.then(r => r.clone().text());
                }
                return response;
            };
        })()""")
        tab.goto(URL + "/")
        self.mount = tab.locator("#glyph-reader")
        if writer:
            tab.locator("#see-ink").click()
        self.ready()

    def box(self, key):
        return self.mount.locator("#" + key)

    def ready(self):
        self.box("model option").first.wait_for(state="attached")
        self.box("submit").wait_for()
        self.check()

    def click(self, k):
        self.box(k).click()

    def check(self):
        assert not self.errors, self.errors[:2]
        assert self.box("window").evaluate("(e)=>e.clientWidth===e.scrollWidth")

    def attach(self, which, data, ext="eqg"):
        root = self.box(which)
        # Input files are changed by the same picker as an ordinary user upload.
        root.locator("input[type=file]").set_input_files(
            dict(
                name=which + "." + ext,
                mimeType="image/png" if ext == "png" else "application/octet-stream",
                buffer=data,
            )
        )
        root.locator(".attachment").wait_for()
        root.locator(".attachment span").filter(has_text=which + "." + ext).wait_for()

    def type(self, k, text, ids=False):
        x = self.box(k)
        if x.locator(".attachment").is_visible():
            x.locator(".remove").click()
        x.locator("select").select_option("ids" if ids else "text")
        x.locator("textarea").fill(json.dumps(text) if ids else text)

    def body(self, response):
        assert response.url == URL + "/answer"
        assert response.request.method == "POST"
        return self.tab.evaluate("() => window.__deskRead").encode("utf8")

    def send(self, name, retain=None):
        t = perf_counter()
        with self.tab.expect_response(
            lambda resp: resp.url == URL + "/answer"
        ) as event:
            self.click("submit")
        got = event.value
        lines = [json.loads(row) for row in self.body(got).splitlines()]
        if "result" not in lines[-1]:
            raise ValueError((name, lines[-1]))
        result = lines[-1]["result"]
        self.box("result").wait_for()
        self.box("overlay").wait_for()
        self.box("address").filter(has_text="Mark").wait_for()
        elapsed = perf_counter() - t
        self.check()
        assert (
            self.box("ink img").evaluate("e=>e.src.split(',')[1]")
            == result["blobs"][result["strips"]["answer"]["png"]]
        )
        blobs, ink = unpack(result)
        if retain is not None:
            folder = retain / name
            folder.mkdir()
            for k, meta in result["strips"].items():
                for prop, ext in (("packet", "eqg"), ("png", "png")):
                    (folder / (k + "." + ext)).write_bytes(blobs[meta[prop]])
            (folder / "trace.json").write_text(
                json.dumps(
                    {k: v for k, v in result.items() if k != "blobs"},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )
        return result, dict(
            name=name,
            seconds=elapsed,
            model=result["reader"],
            display=result["action"],
            channel=[result["input"], result["question_input"]],
            page=result["strips"]["page"]["packet"],
            question=result["strips"]["question"]["packet"],
            answer=result["strips"]["answer"]["packet"],
            answer_png=result["strips"]["answer"]["png"],
            changed=len(result["changed"]),
            previous=result["used_previous"],
            packets=len(ink),
            marks=sum(len(x) for x in ink.values()),
            warm_s=result["warm_s"],
            restore_s=result["restore_s"],
        )

    def down(self, title):
        a = self.box("links").get_by_text(title, exact=True)
        with self.tab.expect_download() as e:
            a.click()
        return e.value.path().read_bytes()

    def snap(self, path):
        self.box("window").evaluate("e=>e.scrollTop=0") if not self.phone else self.box(
            "output"
        ).scroll_into_view_if_needed()
        self.tab.screenshot(path=path)
        self.check()

    def close(self):
        self.check()
        self.tab.close()


def run(browser, folder, writer):
    original = HOME / "reading-a-page-cited-b/read"
    cli = sample_cases(original)
    results = []
    d = Probe(browser, writer)

    def query(name, store=False, probe=d):
        data, summary = probe.send(name, retain=folder if store else None)
        results.append(summary)
        print(
            name,
            summary["channel"],
            repr(data["strips"]["answer"]["text"])[:76],
            round(summary["seconds"], 3),
            flush=True,
        )
        return data

    d.click("example")
    d.box("next").wait_for()
    for j in range(2):
        if j:
            d.click("next")
        r = query(("first", "second")[j], True)
        turn = cli["turns"][j]
        assert r["used_previous"] == bool(j)
        for k in ("answer", "question"):
            assert {
                name: v for name, v in r["strips"][k].items() if name != "framed"
            } == turn[k]
        assert r["strips"]["page"]["packet"] == PRACTICE
        assert r["strips"]["answer"]["packet"] == PINS[j]
        assert d.box("transcript").inner_text() == turn["answer"]["text"]
        if j == 1:
            d.snap(folder / ("desktop.png" if not writer else "desk.png"))
            eqg = d.down("EQG")
            assert sha(eqg) == PINS[1] and d.down("PNG") == base64.b64decode(
                r["blobs"][turn["answer"]["png"]]
            )
            assert json.loads(d.down("IDs")) == turn["answer"]["addresses"]
            assert d.down("TXT").decode() == turn["answer"]["text"]
            ruler = d.down("Framed PNG")
            assert sha(ruler) == r["strips"]["answer"]["framed"]

    d.type("askbox", SCRIPT)
    new = query("new", True)
    assert new["used_previous"] and new["question_input"] == "text"
    prior = new["strips"]["answer"]["packet"]
    d.click("usequestion")
    reused = query("as-question")
    assert (
        reused["strips"]["question"]["packet"] == prior
        and not reused["offered_previous"]
    )
    d.click("usepage")
    d.type("askbox", "What is shown?")
    other = query("as-page")
    assert other["strips"]["page"]["packet"] == reused["strips"]["answer"]["packet"]
    assert not other["offered_previous"]
    d.click("clear")
    # Fresh uploads, also including a lossless framed PNG and a downloaded answer.
    d.attach("paper", eqg)
    d.attach("askbox", ruler, "png")
    files = query("files")
    assert (
        files["strips"]["page"]["packet"]
        == PINS[1]
        == files["strips"]["question"]["packet"]
    )
    d.click("clear")
    d.type("paper", cli["page"]["addresses"], True)
    d.type("askbox", cli["turns"][0]["question"]["addresses"], True)
    ids = query("ids")
    assert ids["input"] == ids["question_input"] == "tokens"
    assert ids["strips"]["answer"]["packet"] == PINS[0]
    d.click("clear")
    tape = Carrier.receive(lexicon(), (original / "page.eqg").read_bytes())
    pos = cli["turns"][0]["evidence"]["start"] + 1
    replacement = anonymous(tape.ink, pos)
    d.attach("paper", replacement.payload)
    d.type("askbox", cli["turns"][0]["question"]["text"])
    raw = query("opaque", True)
    assert raw["strips"]["page"]["packet"] == sha(replacement.payload)
    d.box("export").select_option("page")
    assert d.box("links").locator("a[download$='.txt']").count() == 0
    assert d.down("EQG") == replacement.payload
    target = pos + 1
    mark = d.box("address")
    here = int(mark.inner_text().split()[1])
    # Use the visible glyph coordinates for the real interior mark.
    x, y, a, b = raw["strips"]["page"]["boxes"][pos]
    ov = d.box("overlay")
    bounds = ov.evaluate("c=>[c.clientWidth/c.width,c.clientHeight/c.height]")
    ov.click(position={"x": (x + a) / 2 * bounds[0], "y": (y + b) / 2 * bounds[1]})
    assert int(mark.inner_text().split()[1]) == target, here
    d.click("begin")
    d.click("after")
    d.click("makeclip")
    d.box("clipok").wait_for()
    with d.tab.expect_download() as item:
        d.click("downclip")
    sample = item.value.path().read_bytes()
    tiny = Carrier.receive(lexicon(), sample)
    assert (
        tiny.ink == Folio(replacement.ink.cells[pos : pos + 2])
        and len(tiny.unidentified) == 1
    )
    d.click("clipp")
    d.type("askbox", "What can you see?")
    again = query("selection")
    assert again["strips"]["page"]["packet"] == sha(sample)
    d.click("clear")
    d.type("paper", cli["page"]["text"])
    d.type("askbox", cli["turns"][0]["question"]["text"])
    first = query("typed")
    assert first["strips"]["answer"]["packet"] == PINS[0]
    d.type("askbox", "-" + ("i" * 256))
    d.click("submit")
    d.box("warning").wait_for()
    assert d.box("result").is_hidden() and d.box("antecedent").is_hidden()
    d.type("askbox", SCRIPT)
    fixed = query("after-error")
    assert not fixed["offered_previous"]
    d.click("clear")
    d.box("model").select_option("printed")
    for k, text in (
        ("paper", cli["page"]["text"]),
        ("askbox", cli["turns"][0]["question"]["text"]),
    ):
        src = pictured(text)
        d.attach(k, src, "png")
        (folder / (k + ".png")).write_bytes(src)
    photos = query("two-pictures", True)
    assert (
        photos["input"] == photos["question_input"] == "image"
        and "capture" in photos["strips"]
    )
    d.box("plane").select_option("capture")
    d.box("pageimg").evaluate("e=>e.decode()")
    d.box("plane").select_option("page")
    d.box("pageimg").evaluate("e=>e.decode()")
    d.snap(folder / "photos.png")
    if writer:
        d.click("talk")
        picked = d.tab.evaluate(
            "()=>[session.mode,session.source.field.kind,session.source.field.data]"
        )
        assert picked[:2] == ["ask", "pixels"]
        assert sha(base64.b64decode(picked[2])) == photos["strips"]["answer"]["packet"]
        d.tab.locator("#read-ink").click()
        d.type("askbox", "What is shown?")
        held = query("from-chat")
        assert held["strips"]["page"]["packet"] == photos["strips"]["answer"]["packet"]
    d.click("submit")
    d.click("clear")
    assert d.box("result").is_hidden() and d.box("antecedent").is_hidden()
    d.close()
    mobile = Probe(browser, writer, True)
    assert (
        mobile.box("paper textarea").input_value() == ""
        and mobile.box("result").is_hidden()
    )
    mobile.click("example")
    mobile.box("next").wait_for()
    r = query("phone", probe=mobile)
    assert r["strips"]["answer"]["packet"] == PINS[0] and not r["offered_previous"]
    mobile.click("lang")
    assert "字形" in mobile.box("output").inner_text()
    mobile.snap(folder / "phone.png")
    mobile.close()
    return dict(
        items=results,
        calls=len(results),
        packets=sum(x["packets"] for x in results),
        marks=sum(x["marks"] for x in results),
        unnamed=dict(offset=pos, selected=sha(sample)),
        question=SCRIPT,
        terminal=sha(original / "read.json"),
    )


def main(mode, pid, name):
    assert __debug__ and mode in ("alone", "companion") and name.isalnum()
    folder = ROOT / name
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    before = information(pid)
    if mode == "alone":
        assert before["memory.max"] <= 10 << 30
    start = perf_counter()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            data = run(browser, folder, mode == "companion")
            version = browser.version
        finally:
            browser.close()
    data.update(
        browser=version,
        bindings={str(f): sha(f) for f in FILES},
        mode=mode,
        resources=information(pid),
        seconds=perf_counter() - start,
        saved={
            str(f.relative_to(folder)): sha(f) for f in folder.rglob("*") if f.is_file()
        },
    )
    (folder / "result.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    )
    print(
        data["mode"],
        data["calls"],
        data["packets"],
        data["marks"],
        sha(folder / "result.json"),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
