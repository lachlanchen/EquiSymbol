"""Inspect every pictured case locally, including the first independent command."""

import sys
from playwright.sync_api import sync_playwright
from equisymbol import trace_view
from . import study as s
from .study import A, W, c


WAIT = """() => [...document.images].every(x=>x.closest("[hidden]")||
          (x.complete&&x.naturalWidth>0))"""


def assemble(pin):
    receipt = s.closed("result", pin)
    examples = list(s.roster())
    result = [
        v
        for v in c.consume(
            A / "addresses.jsonl.gz", receipt["files"]["addresses.jsonl.gz"]
        )
        if v["view"] == "picture"
    ]
    pictured = []
    open_ids = None
    for row, files in s.samples(receipt["primary"]):
        if row["view"] != "picture":
            continue
        i = row["example"]
        key, _, q, target = examples[i]
        assert result[i]["source"] == key and result[i]["truth"] == target
        grade = {k: v["complete_exact"] for k, v in result[i]["answers"].items()}
        pictured.append(
            trace_view.one(
                row["record"],
                files,
                error=row["error"],
                source=key.replace("-", " ").capitalize(),
                question=q,
                reference=target,
                grade=grade or None,
            )
        )
        if i == 0:
            open_ids = sorted(c.digest(b) for b in files.values())
    assert len(pictured) == 12
    source = s.closed("run", receipt["primary"])
    external = source["external"]
    if external["code"] == 0:
        live = external["viewer"]
        c.check(W / "answer/index.html", live)
        if receipt["first_reproduced"]:
            first, parts = pictured[0]
            assert live == c.digest(
                trace_view.build([({"record": first["record"]}, parts)])
            )
    return receipt, pictured, open_ids, external


def inspect(browser, path, viewport, rows, screen):
    tab = browser.new_page(viewport=viewport, device_scale_factor=1)
    errors = []
    requests = []
    tab.on("pageerror", lambda e: errors.append(str(e)))
    tab.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    tab.on("request", lambda req: requests.append(req.url.split(":")[0]))
    tab.set_default_timeout(7000)
    tab.goto(path.absolute().as_uri())
    tab.wait_for_function("()=>document.querySelectorAll('option').length>0")
    assert tab.locator("option").count() == len(rows)
    over = "document.documentElement.scrollWidth > innerWidth+1"
    checked = 0
    pickups = 0
    for i, (row, _) in enumerate(rows):
        if i:
            tab.select_option("#question-list", index=i)
        record = row["record"]
        if not record:
            assert tab.is_visible("#failure")
            if not i:
                tab.screenshot(path=screen, full_page=True)
            continue
        for arm in ("continue", "root", "restart", "disabled"):
            if arm != "continue" or i:
                tab.locator("[data-policy=" + arm + "]").click()
            tab.wait_for_function(WAIT)
            assert not tab.evaluate(over)
            assert (
                tab.get_attribute("[data-policy=" + arm + "]", "aria-pressed") == "true"
            )
            q = record["answers"][arm]
            checked += 1
            if q["trace"]:
                assert tab.locator("#seek").get_attribute("max") == str(len(q["trace"]))
                if q["proposed"]["text"] is not None:
                    assert (
                        tab.locator("#interpret").text_content()
                        == q["proposed"]["text"]
                    )
                checks = tab.evaluate("""()=>{
                  const seek=document.querySelector("#seek"),result=[];
                  for(let n=1;n<=Number(seek.max);n++){
                    seek.value=n;
                    seek.dispatchEvent(new Event("input"));
                    const target=[...document.querySelectorAll(".target:not([hidden])")];
                    result.push(target.map(e=>{
                      const w=e.parentElement.querySelector("img");
                      const m=(attr,z)=>Math.round(parseFloat(e.style[attr])*z/100);
                      return [e.parentElement.id,m("left",w.naturalWidth),m("top",w.naturalHeight),m("width",w.naturalWidth),m("height",w.naturalHeight)]
                    }))
                  }
                  seek.value=1;
                  seek.dispatchEvent(new Event("input"));
                  seek.focus();
                  return result
                }""")
                for step, (actual, part) in enumerate(
                    zip(checks, q["trace"], strict=True)
                ):
                    rects = {f: q[f]["boxes"][step] for f in ("proposed", "evidence")}
                    if part["field"]:
                        name = part["field"]
                        rects[name] = record["documents"][name]["input"]["boxes"][
                            part["site"]
                        ]
                    assert sorted(actual) == sorted(
                        [n, x, y, b - x, d - y] for n, (x, y, b, d) in rects.items()
                    )
                    pickups += 1
                if len(q["trace"]) > 1:
                    tab.keyboard.press("ArrowRight")
                    assert tab.input_value("#seek") == "2"
                    tab.click("#prev")
                    assert tab.input_value("#seek") == "1"
                if not i and arm == "continue":
                    tab.evaluate("window.scrollTo(0,0)")
            else:
                assert tab.is_visible("#missing")
            if not i and arm == "continue":
                tab.screenshot(path=screen, full_page=True)
    assert not errors, errors
    assert set(requests) == {"file"}, requests
    tab.close()
    return dict(
        viewport=viewport, methods=checked, positions=pickups, file=c.sha(screen)
    )


def main(pin):
    t = c.start()
    report, rows, ids, external = assemble(pin)
    bind = c.pins(
        [
            A / "result.json",
            A / "run.json",
            s.R / "browser.py",
            "equisymbol/trace_view.py",
            "equisymbol/trace_view.html",
            "equisymbol/trace_view.js",
        ]
    )
    hashes = {
        "index.html": c.install(
            A / "index.html", lambda f: f.write(trace_view.build(rows))
        )
    }
    results = {}
    with sync_playwright() as pw:
        app = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            version = app.version
            for k, x, y in (("desktop", 1352, 900), ("mobile", 390, 844)):
                paper = A / (k + ".png")
                results[k] = inspect(
                    app, A / "index.html", dict(width=x, height=y), rows, paper
                )
                hashes[paper.name] = results[k]["file"]
            if external["code"] == 0:
                results["single"] = inspect(
                    app,
                    W / "answer/index.html",
                    dict(width=1280, height=900),
                    [({"record": external["record"]}, {})],
                    W / "fresh.png",
                )
        finally:
            app.close()
    assert (
        sum(p.stat().st_size for root in (A, W) for p in root.rglob("*") if p.is_file())
        < 500 << 20
    )
    c.verify(bind)
    print(
        "browser",
        c.save(
            A / "browser.json",
            dict(
                bindings=bind,
                files=hashes,
                first=ids,
                observations=results,
                version=version,
                verified=report["verified"],
                cost=c.cost(t),
            ),
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
