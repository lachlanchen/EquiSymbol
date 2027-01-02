"""Offline visible tables for the question and aggregate study. The model receives no table markup."""

from io import BytesIO
import sys
import html
from math import ceil

from PIL import Image
from playwright.sync_api import sync_playwright
from research.reading_tables import screens as base

from . import study as s
from .study import c

WIDTH, HEIGHT, SCALE = 1540, 2940, 2
STYLE = """<!doctype html><html><head><meta charset=utf-8><style>
body {font: 18px/1.45 sans-serif;background:white;color:#161616;margin:0}
table {border-collapse:collapse;max-width:1500px}
th,td {border:1px solid #5c6779;text-align:left;padding:10px 14px;
  font-weight:400; overflow-wrap:anywhere; vertical-align:top; min-width:40px}
th {background-color:#e2e8f0}
</style></head><body><table>"""
EXTRACT = """() => {
 const a = document.querySelector("table"), b=a.getBoundingClientRect();
 return {rect:[b.width,b.height], cells:Array.from(a.rows).map(row=>
   Array.from(row.cells).map(td=>{const pos=td.getBoundingClientRect()
   return {s:td.innerText,box:[pos.x,pos.y,pos.right,pos.bottom],font:getComputedStyle(td).fontFamily}}
   ))};
}"""


def run(pg, case):
    def row(i, xs):
        label = "th" if i == 0 else "td"
        return (
            "<tr>"
            + "".join(f"<{label}>{html.escape(v)}</{label}>" for v in xs)
            + "</tr>"
        )

    pg.set_content(
        STYLE
        + "".join(row(i, r) for i, r in enumerate(case["grid"]))
        + "</table></body></html>"
    )
    record = pg.evaluate(EXTRACT)
    w, h = map(ceil, record["rect"])
    if w > WIDTH or h > HEIGHT:
        pg.set_viewport_size(dict(width=max(WIDTH, w), height=max(HEIGHT, h)))
        record = pg.evaluate(EXTRACT)
        w, h = map(ceil, record["rect"])
    assert all(
        "".join(v["s"].split()) == "".join(text.split())
        for row, xs in zip(record["cells"], case["grid"], strict=True)
        for v, text in zip(row, xs, strict=True)
    )
    data = pg.screenshot(clip=dict(x=0, y=0, width=w, height=h), animations="disabled")
    with Image.open(BytesIO(data)) as im:
        assert im.size == (w * SCALE, h * SCALE)
        im.verify()
    return dict(
        sha=c.digest(data),
        width=w * SCALE,
        height=h * SCALE,
        scale=SCALE,
        source=case["sha"],
        id=case["id"],
        boxes=[[[z * SCALE for z in v["box"]] for v in r] for r in record["cells"]],
    ), data


def main(pin):
    t, b, previous = s.begin(
        "screens",
        [s.R / "screens.py", "research/reading_tables/screens.py"],
        "admit",
        pin,
    )
    assert previous["qualified"] and STYLE == base.STYLE and EXTRACT == base.EXTRACT
    cases = s.lines("sources.jsonl.gz", previous)
    paths = []
    details = []
    with sync_playwright() as driver:
        browser = driver.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-extensions",
                "--disable-background-networking",
            ],
        )
        try:
            version = browser.version
            ctx = browser.new_context(
                viewport=dict(width=WIDTH, height=HEIGHT),
                device_scale_factor=SCALE,
                locale="en-HK",
                java_script_enabled=False,
                service_workers="block",
            )
            pg = ctx.new_page()
            pg.route("**/*", lambda r: r.abort())
            for i, case in enumerate(cases):
                record, raw = run(pg, case)
                details.append(record)
                f = s.W / (record["sha"] + ".png")
                if not f.exists():
                    c.install(f, lambda g: g.write(raw))
                c.check(f, record["sha"])
                paths.append(f)
                if i % 16 == 15:
                    print(i + 1, len(paths), flush=True)
            ctx.close()
        finally:
            browser.close()
    frames = [{key: r[key] for key in ("sha", "id", "source")} for r in details]
    assert len(cases) == previous["selected"]["n"] == len(paths)
    files = s.inventory(set(paths))
    files["wiki-pictures.jsonl.gz"] = c.rows(s.W / "wiki-pictures.jsonl.gz", details)
    files["reader.jsonl.gz"] = c.rows(s.W / "reader.jsonl.gz", frames)
    s.finish(
        "screens",
        t,
        b,
        files,
        selection=pin,
        chromium=version,
        viewport=[WIDTH, HEIGHT],
        scale=SCALE,
        style=c.digest(STYLE),
        images=len(frames),
        largest=max(r["width"] * r["height"] for r in details),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
