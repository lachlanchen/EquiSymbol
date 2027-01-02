"""Render the publisher tables offline. Keep all graphical links in place."""

import sys
from math import floor, ceil
from collections import Counter
from io import BytesIO
from bs4 import BeautifulSoup
from PIL import Image
from playwright.sync_api import sync_playwright
from . import source, study as s
from .study import c

WIDTH, HEIGHT, SCALE = 1600, 3400, 2
REVEAL = r"""k=>{
  const tables=Array.from(document.querySelectorAll("table"));
  const table=tables[k];
  const sections=tables.map(t=>t.closest(".district-details"));
  for(const d of sections) d.classList.add("hide")
  sections[k].classList.remove("hide")
  scrollTo(0,0)
  const extract=el=>{
    const b=el.getBoundingClientRect(), st=getComputedStyle(el);
    const images=Array.from(el.querySelectorAll("img")).map(i=>[i.complete,i.naturalWidth,i.naturalHeight]);
    return {type:el.tagName,visible:el.checkVisibility({opacityProperty:true,visibilityProperty:true}),
      text:el.innerText.trim(),font:st.fontFamily,size:st.fontSize,weight:st.fontWeight,align:st.textAlign,
      color:st.color,background:st.backgroundColor,icons:images,box:[b.left+scrollX,b.top+scrollY,b.right+scrollX,b.bottom+scrollY]};
  };
  return Array.from(table.rows).map((r,no)=>({no,cells:Array.from(r.cells).map(extract)}))
}"""


def clean(t):
    return "".join(t.split())


def selected(rows):
    assert len(rows[0]["cells"]) == 6 and all(
        x["type"] == "TH" for x in rows[0]["cells"]
    )
    keep = [rows[0]]
    for r in rows[1:4]:
        if len(r["cells"]) != 6:
            break
        keep.append(r)
    return keep


def district(pg, index, lang, tables):
    rows = pg.evaluate(REVEAL, index)
    html = tables[index].select("tr")
    assert len(rows) == len(html)
    for r, original in zip(rows, html, strict=True):
        cells = r["cells"]
        assert [clean(a["text"]) for a in cells] == [
            clean(x.get_text())
            for x in original.find_all(["th", "td"], recursive=False)
        ], (lang, index, r["no"])
        assert all(
            z["visible"] and all(done and w > 0 and h > 0 for done, w, h in z["icons"])
            for z in cells
        )
    chosen = selected(rows)
    assert len(chosen) > 1, (lang, index, "first is merged")
    boxes = [x["box"] for r in chosen for x in r["cells"]]
    x, y = (floor(min(v[j] for v in boxes)) for j in (0, 1))
    right, bottom = (ceil(max(v[j] for v in boxes)) for j in (2, 3))
    assert 0 <= x < right <= WIDTH and 0 <= y < bottom, (index, x, right, y, bottom)
    clip = dict(x=x, y=y, width=right - x, height=bottom - y)
    raw = pg.screenshot(clip=clip, animations="disabled")
    with Image.open(BytesIO(raw)) as im:
        assert im.size == ((right - x) * SCALE, (bottom - y) * SCALE)
        gray = im.convert("L")

    def relative(cell):
        a, b, u, v = box = [
            SCALE * (n - m) for n, m in zip(cell["box"], (x, y, x, y), strict=True)
        ]
        lo, hi = gray.crop(
            (ceil(a) + 5, ceil(b) + 5, floor(u) - 5, floor(v) - 5)
        ).getextrema()
        assert not cell["text"] or hi - lo > 35, (lang, index, a, b, lo, hi)
        return {**cell, "box": box}

    parts = []
    for r in chosen:
        local = {key: relative(x) for key, x in zip(s.CELLS, r["cells"], strict=True)}
        parts.append(dict(row=r["no"], **local))
    return dict(
        district=index + 1,
        lang=lang,
        part="dev" if index < 3 else "reserve",
        clip=clip,
        sha=c.digest(raw),
        size=gray.size,
        header=parts[0],
        rows=parts[1:],
        merged=[r["no"] for r in rows if len(r["cells"]) != 6],
    ), raw


def group(ctx, meta, icons):
    pg = ctx.new_page()
    url = meta["page"]["url"]
    known = {x["url"]: x for x in [meta["page"], *icons, *meta["styles"]]}
    used = set()

    def resolve(route):
        link = route.request.url
        item = known.get(link)
        if not item:
            return route.abort()
        used.add(link)
        kind = item["kind"]
        return route.fulfill(
            status=200,
            body=c.check(source.target(link), item["body"]).read_bytes(),
            content_type="image/svg+xml"
            if kind == "svg"
            else "text/" + kind + "; charset=utf-8",
        )

    pg.route("**/*", resolve)
    try:
        pg.goto(url, wait_until="load")
        pg.evaluate("()=>document.fonts.ready.then(()=>true)")
        assert used == set(known), sorted(set(known) - used)
        html = BeautifulSoup(
            source.target(url).read_bytes(), "lxml", from_encoding="utf-8"
        )
        tables = html.select("table")
        assert len(tables) == 18
        for k in range(len(tables)):
            yield district(pg, k, meta["lang"], tables)
    finally:
        pg.close()


def main(pin):
    t, b, symbols = s.begin(
        "capture", [s.R / "source.py", s.R / "capture.py"], "symbols", pin
    )
    doc = s.read("source", symbols["source"])
    b.update(c.pins([s.path("source")]))
    cases = []
    images = {}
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
                viewport={"width": WIDTH, "height": HEIGHT},
                device_scale_factor=SCALE,
                locale="en-HK",
                java_script_enabled=False,
                service_workers="block",
            )
            for page in doc["pages"]:
                for rec, raw in group(ctx, page, symbols["icons"]):
                    assert rec["sha"] not in images
                    images[rec["sha"]] = raw
                    cases.append(dict(index=len(cases), **rec))
            ctx.close()
        finally:
            browser.close()
    counts = Counter(g["part"] + "_" + g["lang"] for g in cases for _ in g["rows"])
    assert len(cases) == 36 and all(counts["reserve_" + lang] >= 30 for lang in s.LANG)
    files = {
        key + ".png": c.install(s.W / (key + ".png"), lambda f: f.write(raw))
        for key, raw in images.items()
    }
    for split in s.PARTS:
        name = split + ".json"
        files[name] = c.save(s.W / name, [g for g in cases if g["part"] == split])
    summary = [
        {
            k: z[k]
            for k in (
                "index",
                "district",
                "lang",
                "part",
                "sha",
                "clip",
                "size",
                "merged",
            )
        }
        | dict(rows=[r["row"] for r in z["rows"]])
        for z in cases
    ]
    print(version, len(images), counts, flush=True)
    s.finish(
        "capture",
        t,
        b,
        files,
        source=symbols["source"],
        symbols=pin,
        counts=counts,
        cases=summary,
        browser=version,
        settings=dict(
            width=WIDTH, height=HEIGHT, scale=SCALE, scripts=False, web_fonts=False
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
