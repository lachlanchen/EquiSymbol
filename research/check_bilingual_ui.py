"""Replay the saved page in an offline tab of the existing workstation desktop."""

import json
from pathlib import Path
import sys
import time

from playwright.sync_api import sync_playwright
from research import check_pocket_browser as checks
from radial import build_bilingual as app


def study(p, folder, edition, entry):
    rows = []
    images = {}
    p.goto(entry.resolve().as_uri() + "?version=more&compare=1&sample=traditional")
    p.wait_for_selector("#readings .reading canvas", state="attached")
    assert p.evaluate("navigator.onLine") is False

    def case(tag):
        assert p.locator("#warning").is_hidden()
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
        result = p.evaluate("""() => {
          const $=id=>document.getElementById(id);
          const pix=c=>[c.width,c.height,...c.getContext("2d").getImageData(0,0,c.width,c.height).data].join();
          const cells=[...document.querySelectorAll("#pstrip canvas")].map(pix);
          const text=Array.from($("p").value);
          if(text.length!==cells.length)throw Error("Expected one scalar per demonstration cell");
          const variants={};
          for(const c of document.querySelectorAll("#readings article")){
            const k=c.dataset.model, item=c.querySelector("small").textContent;
            const start=Number(item.match(/[0-9]+/)[0])-1;
            const shown=[...c.querySelectorAll("canvas")].map(pix);
            if(!shown.length||shown.some((x,i)=>cells[start+i]!==x))throw Error("Not the original cells");
            variants[k]=[start,shown.length,text.slice(start,start+shown.length).join("")];
          }
          const version=$("version").value,[start,k,selected]=variants[version];
          const highlighted=[...document.querySelectorAll("#pstrip .picked")].map(c=>Number(c.dataset.cell));
          if(highlighted.length!==k||highlighted.some((v,i)=>v!==start+i))throw Error("Changed address");
          if(JSON.parse($("projection").textContent).text!==selected)throw Error("Changed answer");
          return {version,redacted:$("hideQ").checked,variants};
        }""")
        assert set(result["variants"]) == set(app.PINS)
        assert edition["arms"][result["version"]]["data_sha256"] in p.locator("#hash").text_content()
        rows.append(dict(test=tag, **result))
        return result["variants"]

    def snap(tag):
        p.evaluate("document.fonts.ready.then(()=>true)")
        p.mouse.move(2, 2)
        p.evaluate("window.scrollTo(0,0)")
        f = folder / (tag + ".png")
        p.screenshot(path=f, full_page=True, animations="disabled")
        images[f.name] = checks.sha(f)

    initial = case("traditional")
    snap("traditional")
    for mode in app.PINS:
        p.select_option("#version", mode)
        assert case("select " + mode) == initial
    p.click('article[data-model="more"] button')
    assert p.locator("#version").input_value() == "more" and case("card selection") == initial
    p.click("#swap")
    case("exchange")
    p.click("#traditional")
    p.click("#detail summary")
    p.check("#hideQ")
    case("hidden")
    assert p.evaluate("""() => {
        const n=document.querySelectorAll("#qstrip canvas").length;
        const all=[...document.querySelectorAll("#fields canvas")];
        const blank=c=>c.getContext("2d").getImageData(0,0,16,16).data.every(x=>x===255);
        return n>0 && all.slice(0,n).every(blank) && !all.slice(n).every(blank);
    }""")
    p.uncheck("#hideQ")
    assert case("restored") == initial
    p.click("#detail summary")
    for k in ("river", "chinese", "story", "orbit", "ferry"):
        if k == "story":
            p.click("#language")
        p.click("#" + k)
        case(k)
        if k in ("river", "ferry"):
            snap(k)
    p.set_viewport_size(dict(width=365, height=895))
    case("narrow")
    snap("compare-narrow")
    p.click("#language")
    p.click("#traditional")
    assert case("small traditional") == initial
    p.locator("#q").fill("新問題")
    assert p.locator("#readings").is_hidden() and p.locator("#saveStrip").is_disabled()
    return dict(comparisons=rows, images=images)


def main(file, pin):
    assert __debug__ and checks.sha(app.FOLDER / "reader/build.json") == pin
    edition = json.loads((app.FOLDER / "reader/build.json").read_bytes())
    entry = Path(file)
    assert checks.sha(entry) == edition["page_sha256"]
    folder = Path(".local/stream-v1/page-encoder/glance/parallel/reader/") / (
        "tab-" + str(time.time_ns())
    )
    folder.mkdir(parents=True)
    print(folder, flush=True)
    issues = []
    types = []
    with sync_playwright() as t:
        browser = t.chromium.connect_over_cdp("http://127.0.0.1:9478")
        context = browser.new_context(
            accept_downloads=False, offline=True, viewport=dict(width=1360, height=940)
        )
        try:
            p = context.new_page()
            p.on("pageerror", lambda e: issues.append(str(e)))
            p.on("request", lambda r: types.append(r.url.split(":", 1)[0]))
            p.set_default_timeout(9500)
            comparison = study(p, folder, edition, entry)
            p.set_viewport_size(dict(width=1360, height=940))
            old = checks.capture(p, folder, entry)
            assert not issues and set(types) <= {"file", "blob"} and types.count("file") == 2
            doc = dict(
                build=pin,
                page=edition["page_sha256"],
                browser=browser.version,
                checker=checks.sha(Path(__file__)),
                original=checks.sha(Path(checks.__file__)),
                protocols=types,
                **comparison,
                **old,
            )
            dst = folder / "browser.json"
            dst.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
            print(checks.sha(dst), len(doc["comparisons"]), len(doc["checks"]))
        except BaseException:
            print(issues, p.locator("#warning").text_content(), p.locator("#status").text_content())
            p.screenshot(path=folder / "error.png")
            raise
        finally:
            context.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
