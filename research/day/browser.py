"""Run against the foreground release, from two tab sizes, using only public office inputs."""

from contextlib import contextmanager
import sys
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image
from playwright.sync_api import sync_playwright
from research.reading_switch.live import ORIGIN, pid
from . import study as s, tasks
from .study import c
from equisymbol.immediate import HEADERS

WEB = s.BASE / "screens"
STYLE = s.CODE / "static"
VIEW = s.PREVIOUS / "01-mixed"
IC = s.BASE / "poster.png"


def response(resp):
    assert resp.ok, resp.status
    items = [json.loads(row) for row in resp.body().splitlines()]
    assert "result" in items[-1], items[-1].get("error")
    value = items[-1]["result"]
    assert all("partial" in msg for msg in items[:-1])
    answer = value["reading"]["reply"]
    if answer["answer"]:
        from base64 import b64decode

        assert (
            c.digest(b64decode(value["images"]["answer"]["eqg"]))
            == answer["answer"]["sha"]
        )
    yield value, len(items) - 1


def verify_bounds(tab):
    bounds = tab.evaluate("""() => {
      let b=[...document.querySelectorAll('#ask,#entry,#send,#mode,header,#chat,.returned')].filter(x=>x.clientWidth>0);
      return [document.body.scrollWidth-window.innerWidth,...b.map(n=>Math.max(n.getBoundingClientRect().right-window.innerWidth,-n.getBoundingClientRect().left,n.scrollWidth-n.clientWidth))];
    }""")
    assert max(bounds) <= 2, bounds


def snapshot(tab, name):
    verify_bounds(tab)
    tab.evaluate("() => document.fonts.ready")
    p = WEB / (name + ".png")
    data = tab.screenshot(animations="disabled")
    return c.install(p, lambda fd: fd.write(data))


def enroll(tab):
    tab.on("dialog", lambda d: d.dismiss())
    result = tab.goto(ORIGIN + "/")
    assert result.ok and result.headers["cache-control"] == "no-store"
    assert (
        result.headers["content-security-policy"] == HEADERS["Content-Security-Policy"]
    )
    tab.wait_for_selector("#file:enabled")
    return tab.evaluate("() => fetch('/about').then(r=>r.json())")


def reset(tab):
    if not tab.locator("#new").is_visible():
        tab.click("#toggle")
    tab.click("#new")
    tab.wait_for_selector("#stage.empty")


def ask(tab, question):
    count = tab.locator(".returned").count()
    if question:
        tab.fill("#ask", question)
    start = perf_counter()
    with tab.expect_response(ORIGIN + "/answer") as grab:
        tab.click("#send")
    raw, partial = next(response(grab.value))
    tab.wait_for_function(
        "n=>document.querySelectorAll('.returned').length===n+1", arg=count
    )
    delta = perf_counter() - start
    assert not tab.locator("#note").is_visible()
    verify_bounds(tab)
    r = raw["reading"]["reply"]
    out = tab.locator(".returned").last
    label = "Lines" if raw["model"] == "native" else "Qwen3-VL-" + raw["model"].upper()
    assert label in out.locator(".stamp").inner_text()
    print("reply", raw["mode"], raw["model"], r["stop"], round(delta, 3), flush=True)
    return raw, dict(
        model=raw["model"],
        mode=raw["mode"],
        answer=r["text"],
        stop=r["stop"],
        stream=r["answer"],
        chunks=partial,
        wall=delta,
        count=r["details"].get("questions"),
        images=r["details"].get("photos"),
    )


@contextmanager
def browser():
    with sync_playwright() as play:
        br = play.chromium.launch(
            headless=True,
            executable_path="/usr/bin/google-chrome",
            args=["--disable-gpu", "--disable-background-networking", "--no-first-run"],
        )
        try:
            yield br
        finally:
            br.close()


def trials(br, size, folder, ledger, office, rows):
    mobile = size == "phone"
    shape = {"width": 390, "height": 844} if mobile else {"width": 1440, "height": 935}
    ctx = br.new_context(
        viewport=shape,
        locale="zh-CN" if mobile else "en-US",
        device_scale_factor=1,
        accept_downloads=True,
    )
    errors = []
    net = []
    ctx.set_default_timeout(90000)
    ctx.on(
        "request",
        lambda r: net.append(r.url)
        if not r.url.startswith(("blob:", "data:", ORIGIN + "/"))
        else None,
    )
    tab = ctx.new_page()
    tab.on("pageerror", lambda e: errors.append(str(e)[:120]))
    desk = enroll(tab)
    assert desk["writer"] == ledger["writer"] and desk["weights"] == ledger["weights"]
    assert tab.locator("html").get_attribute("lang") == ("zh" if mobile else "en")
    shots = {}
    seen = []

    def capture(label):
        shots[label] = snapshot(tab, size + "-" + label)

    capture("start")

    def run(name, question):
        v, w = ask(tab, question)
        seen.append(dict(key=name, **w))
        return v

    def match(record, old):
        r = record["reading"]["reply"]
        assert r["text"] == old["answer"] and r["stop"] == old["stop"]

    a = 6 if mobile else 0
    name, _, steps = tasks.QA[a]
    old = office[name]
    for j, x in enumerate(steps):
        v = run("chat" + str(j), x[0])
        assert v["reading"]["reply"]["details"]["questions"] == j + 1
        match(v, old["turns"][j])
    capture("chat")
    other = ctx.new_page()
    enroll(other)
    assert (
        other.locator(".returned").count() == 0
        and other.locator("#ask").input_value() == ""
    )
    assert len(other.evaluate("()=>Object.keys(localStorage)")) == 0
    assert len(other.evaluate("()=>Object.keys(sessionStorage)")) == 0
    other.close()
    with tab.expect_download() as grab:
        tab.click("#save")
    txt = grab.value.path().read_text()
    assert all(x["answer"] in txt for x in old["turns"])
    assert all(x[0] in txt for x in steps)
    # An invalid upload must not change an existing answer or poison a later one.
    error = tab.evaluate("""async () => {const r=await fetch('/answer',{method:'POST',headers:{'Content-Type':'application/json'},
             body:JSON.stringify({mode:'read',page:{kind:'pixels',data:'BAD!'},question:{kind:'text',data:'test'}})});
             return [r.status,await r.text()]}""")
    assert error[0] in (200, 400) and "error" in error[1] and "BAD!" not in error[1]
    assert tab.locator(".returned").count() == 2
    reset(tab)
    # Interrupt a real generation after a visible prefix and leave no message.
    cancel = "Write 150 numbered lines about the changing colors of an evening sky."
    tab.fill("#ask", cancel)
    tab.click("#send")
    tab.wait_for_selector(".live .body:not(:empty)")
    tab.click("#send.abort")
    tab.wait_for_selector("#stage.empty")
    assert (
        tab.locator("#ask").input_value() == cancel
        and not tab.locator(".returned").count()
    )
    assert tab.locator("#note").is_visible()
    tab.fill("#ask", "")
    tab.wait_for_function(
        """async()=>{const r=await fetch('/answer',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});await r.text();return r.status!==409}""",
        polling=150,
    )
    # Paste the original page through a browser file clipboard event.
    import base64

    paste = base64.b64encode((VIEW / "input.png").read_bytes()).decode("ascii")
    tab.evaluate(
        """data=>{
      let f=new File([Uint8Array.from(atob(data),c=>c.charCodeAt(0))],'report.png',{type:'image/png'});
      let dt=new DataTransfer();dt.items.add(f);
      document.dispatchEvent(new ClipboardEvent('paste',{clipboardData:dt,bubbles:true,cancelable:true}));
    }""",
        paste,
    )
    tab.wait_for_selector("#attachments .chip")
    assert tab.input_value("#mode") == "read"
    from research.page_view.check import examples

    passage = examples()[0]
    v = run("clip", passage["q"])
    match(v, rows["01-mixed"])
    assert v["reading"]["reply"]["region"] and v["model"] == "native"
    capture("lines")
    tab.click(".returned .spot")
    tab.wait_for_selector("#inside .frame img")
    capture("source")
    tab.click("#close")
    tab.click(".returned .glyphs")
    with tab.expect_download() as download:
        tab.get_by_text("answer.eqg", exact=True).click()
    assert c.sha(download.value.path()) == v["reading"]["reply"]["answer"]["sha"]
    from equisymbol.reading_switch import observe, spelling

    saved = observe(download.value.path()).marks
    assert spelling(saved) == v["reading"]["reply"]["text"]
    with tab.expect_download() as download:
        tab.get_by_text("answer.png", exact=True).click()
    assert c.sha(download.value.path()) == v["images"]["answer"]["sha"]
    tab.click("#close")
    if not mobile:
        tab.locator(".returned .tools button").last.click()
        assert tab.input_value("#mode") == "ask"
        follow = run(
            "continue", "What number was your last answer? Give just the number."
        )
        assert follow["reading"]["reply"]["details"]["questions"] == 2
    # Changing the source starts a separate conversation.
    tab.set_input_files("#pick", s.PREVIOUS.parent / "automatic/000022/page.eqg")
    tab.wait_for_selector("#stage.empty")
    tab.wait_for_selector("#attachments .chip")
    assert tab.input_value("#mode") == "read"
    tab.select_option("#mode", "native")
    tab.click("#visual")
    tab.set_input_files("#pick", VIEW / "question.eqg")
    tab.wait_for_selector("#attachments .chip:nth-child(2)")
    w = run("glyph", None)
    assert w["model"] == "native"
    assert w["reading"]["reply"]["text"] == v["reading"]["reply"]["text"]
    reset(tab)
    tab.click("#paste")
    tab.fill("#passage", passage["passage"])
    tab.click("#acceptText")
    tab.select_option("#mode", "native")
    typed = run("paste", passage["q"])
    assert typed["reading"]["reply"]["answer"] == w["reading"]["reply"]["answer"]
    # Convert an uncut original into two real streams, without reading a PDF layer.
    reset(tab)
    tab.click("#file")
    tab.set_input_files("#pick", VIEW / "input.png")
    with tab.expect_response(ORIGIN + "/ink") as camera:
        tab.click(".intoInk")
    assert camera.value.ok, camera.value.status
    response = camera.value.json()
    tab.wait_for_selector("#proofread", timeout=15000)
    draft = response["draft"]
    assert tab.input_value("#proofread") == draft["text"]
    assert 1 <= len(draft["boxes"]) == len(draft["text"])
    assert tab.evaluate(
        "() => {let x=document.querySelector('dialog');return x.scrollWidth<=x.clientWidth+1}"
    )
    from equisymbol import reading_switch as sw
    from radial.stream_folio import Glyph

    img = sw.observe((VIEW / "input.png").read_bytes()).picture()
    for label, code in [("ink", 0), ("proposal", 1)]:
        with tab.expect_download() as packet:
            tab.locator("#inside .links button").nth(code).click()
        saved = packet.value.path()
        assert c.sha(saved) == draft[label]["sha"]
        stream = sw.observe(saved.read_bytes()).marks
        assert sw.card(stream) == draft[label]
        if label == "ink":
            assert all(
                Glyph.from_image(img.crop(b)) == g
                for b, g in zip(draft["boxes"], stream.ink.cells, strict=True)
            )
    tab.locator("canvas.indexInk").click()
    assert tab.evaluate(
        "() => {const a=document.getElementById('proofread');return a.selectionEnd>a.selectionStart}"
    )
    capture("glyphs")
    tab.click("#useReading")
    assert not tab.locator(".intoInk").count()
    glyph_live = run("camera", passage["q"])
    assert glyph_live["model"] == "native"
    tab.click("#attachments .chip button:first-child")
    tab.click("#actions .primary")
    tab.wait_for_selector("#stage.empty")
    tab.click(".intoInk")
    tab.wait_for_selector("#proofread", timeout=15000)
    tab.fill("#proofread", passage["passage"])
    # Exercise a manual edit even if the initial transcription happened to be exact.
    if draft["text"] == passage["passage"]:
        tab.fill("#proofread", passage["passage"] + " ")
    tab.click("#useReading")
    assert tab.evaluate("() => session.source.field.kind==='text'")
    assert tab.input_value("#mode") == "read"
    adjusted = run("edited", passage["q"])
    assert adjusted["model"] == "native"
    ink = dict(
        n=len(draft["boxes"]),
        unknown=draft["proposal"]["unidentified"],
        camera=response["camera"],
        observed=draft["ink"]["sha"],
        proposed=draft["proposal"]["sha"],
        matched=glyph_live["reading"]["reply"]["text"] == v["reading"]["reply"]["text"],
        after_edit=adjusted["reading"]["reply"]["text"]
        == v["reading"]["reply"]["text"],
    )
    reset(tab)
    # A two-page PDF uses different public posters on each page.
    tab.click("#file")
    tab.set_input_files("#pick", folder / "notices.pdf")
    tab.wait_for_selector("#take:enabled")
    tab.fill("#number", "2")
    tab.press("#number", "Enter")
    tab.wait_for_selector("#take:enabled")
    tab.click("#take")
    assert "2" in tab.locator("#attachments").inner_text()
    capture("pdf")
    tab.select_option("#mode", "ask")
    param = tasks.QA[11][2][0][0]
    thepage = run("pdf", param)
    assert thepage["reading"]["reply"]["details"]["photos"] == 1
    capture("answer")
    tab.locator(".chip .icon").click()
    tab.wait_for_selector("#stage.empty")
    assert tab.locator("#attachments .chip").count() == 0
    if not tab.locator("#erase").is_visible():
        tab.click("#toggle")
    tab.click("#erase")
    tab.click("#actions .primary")
    assert (
        tab.locator(".returned").count() == 0
        and tab.locator("#sessions button").count() == 1
    )
    verify_bounds(tab)
    assert not errors, errors
    assert not net
    ctx.close()
    return dict(
        answers=seen,
        shots=shots,
        ink=ink,
        shape=shape,
        no_external_requests=True,
        cancelled=True,
        empty_second_tab=True,
        clean=True,
        txt=c.digest(txt),
    )


def main(pin, owner):
    assert int(owner) == pid()
    t, b = s.begin(
        "browser",
        s.file("check"),
        s.file("result"),
        s.ROOT / "browser.py",
        "tools/ilm-daily",
        s.CODE / "boot.py",
        s.CODE / "server.py",
        s.CODE / "capture.py",
        "equisymbol/draft_reader.py",
        s.CODE / "desk.py",
        "equisymbol/reading_switch.py",
        *sorted(STYLE.glob("*")),
    )
    check = s.read("check", pin)
    report = s.read("result", check["result"])
    writer = report["provisional"]
    arm = s.read("8b", report["seal"])
    if writer == "2b":
        arm = s.read("2b", arm["parent"])
    assert arm["bindings"][str(s.CODE / "desk.py")] == c.sha(s.CODE / "desk.py")
    scores = report["systems"][writer]
    office = {x["name"]: x for x in scores["threads"]}
    rows = {x["name"]: x for x in scores["screens"] if x["set"] == "page"}
    with TemporaryDirectory(dir=s.WORK) as f, browser() as br:
        path = Path(f)
        with Image.open(IC) as one, Image.open(s.BASE / "library.png") as two:
            one.save(
                path / "notices.pdf",
                resolution=144,
                quality=95,
                save_all=True,
                append_images=[two],
            )
        screens = {
            w: trials(br, w, path, arm["model"], office, rows)
            for w in ("desktop", "phone")
        }
        browser_version = br.version
    assert int(owner) == pid()
    s.end(
        "browser",
        t,
        b,
        version=browser_version,
        desk=arm["model"],
        screens=screens,
        check=pin,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
