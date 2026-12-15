"""Reconstruct the paired browser from the public edition, save offline, replay pixels."""

from __future__ import annotations

import base64
from contextlib import contextmanager
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from threading import Thread
from urllib.parse import urlsplit, urlencode
from zipfile import ZipFile

from playwright.sync_api import sync_playwright
from radial import form_ink as ink
from radial.build_chronicle import DEFAULT
from radial.build_print_reader import LOCAL, PAGE, SCORE, OFFLINE
from radial.trace_forms import KEY
from radial.trace_print import PrintReader, PREP
from radial.form_material import read, sha
from radial.stream_folio import Folio
from radial.stream_ink_sheet import unpack

EXAMPLE = "Show 水 in seal script, then bronze."
ZH = "先看「水」的小篆，再看金文。"
CASES = ("serif", "sans", "alternating")


@contextmanager
def loopback(files):
    served = []

    class Local(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            name = urlsplit(self.path).path
            if name not in files:
                self.send_error(404)
                return
            body = files[name]
            served.append(name)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    http = ThreadingHTTPServer(("127.0.0.1", 0), Local)
    t = Thread(target=http.serve_forever, daemon=True)
    t.start()
    try:
        yield "http://127.0.0.1:%d" % http.server_port, served
    finally:
        http.shutdown()
        http.server_close()
        t.join()


def ready(frame):
    frame.locator("body[data-ready=true] #read[aria-busy=false], #status.error").first.wait_for(
        state="attached"
    )
    assert frame.locator("#status.error").count() == 0, frame.locator("#status").inner_text()
    assert frame.evaluate("document.documentElement.scrollWidth<=innerWidth+1")


def select(frame, mode):
    frame.locator("#typeChoice").select_option(mode)
    ready(frame)


def expected(x, mode):
    return Folio(
        tuple(
            ink.as_glyph(ink.print_cell(c, int(mode == "sans" or mode == "alternating" and i % 2 == 0)))
            for i, c in enumerate(x)
        )
    )


def inspect(frame, vol, original):
    ready(frame)
    frame.evaluate("""()=>{window.collected=new Promise(resolve=>{
       document.addEventListener('equiform-export',async({detail})=>{
       const bytes=new Uint8Array(await detail.blob.arrayBuffer()),chunks=[]
       for(let i=0;i<bytes.length;i+=8192)chunks.push(String.fromCharCode(...bytes.subarray(i,i+8192)))
       resolve(btoa(chunks.join('')))
       },{once:true})
       })}""")
    frame.locator("#bundle").click()
    raw = base64.b64decode(frame.evaluate("window.collected"), validate=True)
    with ZipFile(BytesIO(raw)) as f:
        assert len(f.namelist()) == 5 and f.testzip() is None
        meta = json.loads(f.read("selection.json"))
        packet = f.read("address.bin")
        cells = unpack(f.read("ask.html"))
        got = unpack(f.read("glyphs.html"))
        assert got == Folio.read(f.read("glyphs.png")) and cells == original
    assert meta["print_relation"] == PREP
    direct = vol.deliver(cells)
    rebuilt = vol.deliver(cells, packet=packet)
    assert (
        direct.packet == packet
        and direct.reply == rebuilt.reply == got
        and got.cells[0] == original.cells[meta["position"]]
    )
    assert meta["order"] == direct.detail["order"] and meta["heading"] == direct.detail["heading"]
    norm = vol.faces.observe(cells)
    changed = sum(g != t for g, t in zip(ink.cells(cells), norm, strict=True))
    if changed:
        witness = frame.locator("#projectedMarks canvas").evaluate_all("""async els=>Promise.all(els.map(async canvas=>{
          const raw=canvas.getContext('2d').getImageData(0,0,canvas.width,canvas.height).data
          return PocketEngine.sha(raw)
        }))""")
        assert witness == [sha(ink.as_glyph(g).rgba) for g in norm]
    else:
        assert frame.locator("#projectedMarks canvas").count() == 0
    return dict(
        wire=packet.hex(),
        question=cells.fingerprint,
        output=got.fingerprint,
        changes=changed,
        heading=meta["heading"],
        order=meta["order"],
        selected=meta["position"],
        count=len(got),
        original_selected=got.cells[0].digest,
    )


def check_relation(frame, vol, inner, manifest):
    data = json.loads(inner.partition(KEY)[2].partition(b"</script>")[0])
    second = gzip.decompress(base64.b64decode(data["second"]["tiles"]["data"], validate=True))
    observed = frame.evaluate(
        """async data=>{
        const a=await ChronicleReader.unpack(data.font.tiles)
        const first=new Map(Array.from(data.font.chars,(k,i)=>[k,a.subarray(i*1024,1024*(i+1))]))
        const body=ChronicleReader.body
        const view=await window.confirmProjection(data.second,first,ChronicleReader.unpack,body,ChronicleReader.cellInk)
        const b=await ChronicleReader.unpack(data.second.tiles)
        let count=0,mutants=0
        const result=new Uint8Array(b.length)
        for(let i=0;i<b.length;i+=1024){
          const cell=body(b.subarray(i,i+1024))
          result.set(view.canonical(cell),i)
          if(view.compare(cell)) count++
          cell.rgba[3]=254
          if(view.checked(()=>true)(view.canonical(cell))===null)mutants++
        }
        return [await PocketEngine.sha(result),count,mutants]
    }""",
        {"font": data["font"], "second": data["second"]},
    )
    result = [vol.faces(second[i : i + 1024]) for i in range(0, len(second), 1024)]
    assert observed == [sha(b"".join(result)), manifest["redirected"], len(result)]
    return dict(digest=observed[0], edits=observed[1], alpha_rejected=observed[2], cells=len(result))


def main():
    import torch

    torch.set_num_threads(1)
    start = perf_counter()
    manifest = json.loads((LOCAL / "preview.json").read_text())
    inner = read(OFFLINE, manifest["edition"])
    web = read(LOCAL / "print.html", manifest["web"])
    source = read(DEFAULT, PAGE)
    vol = PrintReader.load()
    errors = []
    replies = {}
    shots = {}

    def snap(p, name):
        target = LOCAL / f"{name}.png"
        shots[name] = sha(p.screenshot(path=target, full_page=True, animations="disabled"))

    def check(p):
        p.set_default_timeout(45000)
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.on("console", lambda m: errors.append(m.text[:260]) if m.type == "error" else None)

    params = urlencode(dict(lang="en", face="alternating", q=EXAMPLE))
    with sync_playwright() as api:
        browser = api.chromium.connect_over_cdp("http://127.0.0.1:9478")
        browser_version = browser.version
        with loopback({"/forms.html": source, "/print.html": web}) as (base, served):
            context = browser.new_context(viewport=dict(width=1450, height=980), accept_downloads=True)
            try:
                p = context.new_page()
                check(p)
                p.goto(base + "/print.html?" + params, wait_until="domcontentloaded")
                p.locator("iframe").wait_for()
                frame = p.frames[-1]
                ready(frame)
                assert frame.locator("#q").input_value() == EXAMPLE
                assert frame.locator("html").get_attribute("lang").startswith("en")
                snap(p, "mixed")
                replies["loaded"] = inspect(frame, vol, expected(EXAMPLE, "alternating"))
                with p.expect_download() as d:
                    frame.locator("#saveReader").click()
                assert d.value.suggested_filename == "EquiSymbol-Print.html"
                read(d.value.path(), manifest["edition"])
                assert served == ["/print.html", "/forms.html"]
            except Exception:
                if not p.is_closed():
                    p.screenshot(path=LOCAL / "failed-web.png")
                print(errors[:3])
                raise
            finally:
                context.close()
        context = browser.new_context(
            offline=True, viewport=dict(width=1450, height=980), accept_downloads=True
        )
        schemes = []
        try:
            p = context.new_page()
            check(p)
            p.on("request", lambda r: schemes.append(urlsplit(r.url).scheme))
            p.goto(OFFLINE.as_uri() + "?" + params, wait_until="domcontentloaded")
            ready(p)
            assert not p.locator("#saveReader").is_visible()
            for lang, q in [("en", EXAMPLE), ("zh", ZH)]:
                if lang == "zh":
                    p.locator("#language").click()
                    p.locator("#q").fill(q)
                    p.locator("#read").click()
                    ready(p)
                for mode in CASES:
                    select(p, mode)
                    replies[lang + mode] = inspect(p, vol, expected(q, mode))
                    if mode == "sans":
                        snap(p, lang + "-print")
                assert len({replies[lang + m]["wire"] for m in CASES}) == 1
                assert (
                    replies[lang + "serif"]["original_selected"]
                    != replies[lang + "sans"]["original_selected"]
                )
                assert replies[lang + "serif"]["heading"] == "水"
            assert replies["loaded"] == replies["enalternating"]
            p.set_viewport_size(dict(width=390, height=846))
            ready(p)
            snap(p, "narrow")
            q = expected(EXAMPLE, "sans")
            from radial.stream_ink_sheet import sheet

            p.locator("#imageFile").set_input_files(
                dict(name="untitled.html", mimeType="text/html", buffer=sheet(q))
            )
            ready(p)
            replies["anonymous"] = inspect(p, vol, q)
            assert replies["anonymous"] == replies["ensans"]
            p.locator("#imageFile").set_input_files(
                dict(name="frame.png", mimeType="image/png", buffer=q.framed())
            )
            ready(p)
            replies["image"] = inspect(p, vol, q)
            assert replies["image"] == replies["ensans"]
            assert not errors and set(schemes) <= {"file", "data", "blob"}
            src = (Path("radial/offline/print_palette.js")).read_text()
            assert src.encode() in inner
            p.evaluate("()=>{window.confirmProjection=(" + src + ")}")
            relation = check_relation(p, vol, inner, manifest)
        except Exception:
            if not p.is_closed():
                p.screenshot(path=LOCAL / "failed.png")
            print(errors[:3])
            raise
        finally:
            context.close()
    report = dict(
        verified=True,
        edition=manifest["edition"],
        web=manifest["web"],
        source=PAGE,
        score=SCORE,
        version=browser_version,
        requests=served,
        offline_schemes=sorted(set(schemes)),
        palette=relation,
        checks=replies,
        pictures=shots,
        seconds=perf_counter() - start,
        script=sha(Path(__file__).read_bytes()),
    )
    (LOCAL / "check.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    )
    print(report["palette"], len(replies), report["seconds"])


if __name__ == "__main__":
    main()
