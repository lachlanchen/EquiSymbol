"""Verify self-contained reading notebooks on a disconnected browser."""

from base64 import b64decode, b64encode
from hashlib import sha256
from tempfile import TemporaryDirectory
from pathlib import Path
import sys

from playwright.sync_api import sync_playwright

WIDE = dict(width=1320, height=980)
NARROW = dict(width=376, height=822)
ORACLE = Path("evidence/stream-v1/page-alphabet/browser/oracle")
COMMON = dict(
    headless=True,
    args=[
        "--disable-gpu",
        "--disable-background-networking",
        "--disable-dev-shm-usage",
    ],
)


def digest(b):
    return sha256(b).hexdigest()


def pull(download):
    assert download.failure() is None
    b = Path(download.path()).read_bytes()
    download.delete()
    return b


def inspect(browser, html, expected, *, language=None, picture=None):
    assert html.startswith(b"<!doctype html>")
    errors = []
    downloaded = []
    with TemporaryDirectory() as d:
        sheet = Path(d) / "notebook.html"
        sheet.write_bytes(html)
        context = browser.new_context(
            offline=True, accept_downloads=True, viewport=WIDE
        )
        try:
            view = context.new_page()
            view.on(
                "request",
                lambda r: None
                if r.url == sheet.as_uri() or r.url.startswith("data:")
                else errors.append("external request"),
            )
            view.on("pageerror", lambda e: errors.append("viewer failed"))
            view.goto(sheet.as_uri())
            assert view.locator("article").count() == len(expected)
            assert view.locator("script,iframe,object,link,form,embed").count() == 0
            assert view.evaluate(
                """()=>!window.injection && ![...document.querySelectorAll('*')].some(n=>[...n.attributes].some(a=>/^on/i.test(a.name)))"""
            )
            assert view.evaluate("""()=>[...document.images].every(n=>n.naturalWidth>0&&n.naturalHeight>0)&&
               [...document.links].every(n=>n.getAttribute("href").startsWith("#reading-")||n.hasAttribute("data-file"))""")
            if language:
                assert view.locator("html").get_attribute("lang") == language
            for i, row in enumerate(expected):
                panel = view.locator("article").nth(i)
                assert panel.get_attribute("data-mode") == row["mode"]
                assert (
                    panel.locator("[data-complete]").get_attribute("data-complete")
                    == str(row["complete"]).lower()
                )
                assert (
                    panel.locator("[data-stop]").get_attribute("data-stop")
                    == row["stop"]
                )
                if "label" in row:
                    assert panel.locator("h2").text_content() == row["label"]
                if row.get("answer") is not None:
                    assert panel.locator(".words").text_content() == row["answer"]
                entries = panel.locator("[data-file]").evaluate_all(
                    """nodes=>nodes.map(n=>[n.dataset.file,n.dataset.sha256,n.getAttribute('src')||n.getAttribute('href')])"""
                )
                assert (
                    len({name for name, _, _ in entries})
                    == len(entries)
                    == len(row["files"])
                )
                for name, hashcode, data in entries:
                    mt, stream = data.split(",", 1)
                    assert mt == (
                        "data:image/png;base64"
                        if name.endswith(".png")
                        else "data:application/octet-stream;base64"
                    )
                    b = b64decode(stream, validate=True)
                    assert b == row["files"][name] and digest(b) == hashcode
                if "answer.eqg" in row["files"]:
                    with view.expect_download(timeout=6000) as item:
                        panel.locator('[download="answer.eqg"]').click()
                    assert pull(item.value) == row["files"]["answer.eqg"]
                    downloaded.append(digest(row["files"]["answer.eqg"]))
            if picture:
                view.evaluate("window.scrollTo(0,0)")
                view.screenshot(
                    path=str(picture), full_page=True, animations="disabled"
                )
            for size in [WIDE, NARROW]:
                view.set_viewport_size(size)
                for opened in [True, False]:
                    assert view.evaluate(
                        """open=>{document.querySelectorAll('details').forEach(n=>n.open=open);
                      return document.documentElement.scrollWidth<=window.innerWidth+1}""",
                        opened,
                    )
            assert not errors
        finally:
            context.close()
    return dict(
        turns=len(expected),
        bytes=len(html),
        sha256=digest(html),
        files=sum(len(r["files"]) for r in expected),
        downloads=downloaded,
    )


def fixture(path):
    code = (
        Path(path)
        .read_text()
        .split("const NOTEBOOK_SHEET=", 1)[1]
        .split("function addResult(parsed, label)", 1)[0]
    )
    bits = {
        k: (ORACLE / k).read_bytes()
        for k in ("answer.png", "answer.eqg", "drawings.eqg")
    }
    label = "漢字 ‹early› & </h2><script>window.injection=1</script>"
    expected = [
        dict(
            mode="fixture",
            stop="eos",
            complete=True,
            label=label,
            answer="水",
            files=bits,
        ),
        dict(mode="fixture", stop="cap", complete=False, files={}),
    ]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(**COMMON)
        try:
            tab = browser.new_page()
            with TemporaryDirectory() as d:
                p = Path(d) / "local.html"
                p.write_text("<!doctype html><html><body></body></html>")
                tab.goto(p.as_uri())
                tab.add_script_tag(content="const NOTEBOOK_SHEET=" + code)
                result = tab.evaluate(
                    """async ([label,files])=>{
                     const assets=files.map(([key,expected,encoded])=>({key,expected,file:new Blob([Uint8Array.from(atob(encoded), c=>c.charCodeAt(0))])}));
                     const turn={base:"answer",answer:"水",title:"Forms",label,stop:"eos",ok:true,mode:"fixture",seconds:1,files:assets,notes:["閲讀"]};
                     const broken={...turn,stop:"cap",answer:null,ok:false,files:[]};
                     const valid=await (await notebook([turn,broken],true)).text();
                     const failures=[];
                     for(const file of [{...assets[0],expected:"0".repeat(64)}, {...assets[1],key:"../answer.eqg"},
                                        {...assets[1],file:{size:48*1024*1024+1}}]) {
                         try { await notebook([{...turn,files:[file]}],false); failures.push("missed"); }
                         catch(e) { failures.push(e.message); }
                     }
                     return {valid,failures};
                }""",
                    [
                        label,
                        [
                            [k, digest(v), b64encode(v).decode()]
                            for k, v in bits.items()
                        ],
                    ],
                )
            assert result["failures"] == ["integrity", "integrity", "size"]
            audit = inspect(
                browser, result["valid"].encode(), expected, language="zh-Hans"
            )
            print(
                "Verified",
                audit["turns"],
                "cards,",
                audit["files"],
                "originals and",
                len(audit["downloads"]),
                "offline glyph file",
            )
        finally:
            browser.close()


if __name__ == "__main__":
    fixture(sys.argv[1])
