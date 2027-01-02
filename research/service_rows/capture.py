"""Offline screen captures of intact contiguous groups of publisher table rows."""

from collections import Counter
from io import BytesIO
from math import floor, ceil
import re
import sys

from bs4 import BeautifulSoup
from PIL import Image
from playwright.sync_api import sync_playwright

from . import source, study as s
from .study import c

CODE = [
    *source.CODE,
    s.R / "capture.py",
    s.A / "lists.md",
    "tests/test_service_rows.py",
]
WIDTH, HEIGHT, SCALE = 1366, 3800, 2
LABELS = {"en": ["Address", "Tel"], "tc": ["地址", "電話"]}
FIELDS = ("name", "address", "phone")
META = r"""()=>{
 const tables=Array.from(document.querySelectorAll("table"));
 const extract=el=>{
   const rec=el.getBoundingClientRect(), st=getComputedStyle(el);
   const visible=el.checkVisibility({opacityProperty:true,visibilityProperty:true});
   return {type:el.tagName,visible,text:el.innerText.trim(),font:st.fontFamily,size:st.fontSize,weight:st.fontWeight,box:[rec.left+scrollX,rec.top+scrollY,rec.right+scrollX,rec.bottom+scrollY]};
 };
 return tables.map(table=>Array.from(table.rows).map((tr,no)=>({
     no,contact:extract(tr),cells:Array.from(tr.cells).map(extract)})));
}"""


def groups(rows):
    for i in range(0, len(rows), 4):
        if len(rows) - i == 1 and i:
            break
        yield rows[i:] if len(rows) - i <= 5 else rows[i : i + 4]


def blocks(rows, lang):
    assert len(rows[0]["cells"]) == 1
    values = []
    for row in rows[1:]:
        cells = row["cells"]
        assert len(cells) == 3 and all(x["text"] and x["visible"] for x in cells)
        if cells[0]["type"] == "TH":
            assert [x["text"] for x in cells[1:]] == LABELS[lang]
            assert all(x["type"] == "TH" for x in cells)
            values.append((row["no"], []))
        else:
            assert all(x["type"] == "TD" for x in cells)
            assert len(re.sub(r"\D", "", cells[2]["text"])) == 8
            values[-1][1].append(row)
    assert all(x for _, x in values)
    return values


def picture(page, block, desc, index, header):
    boxes = [q["box"] for row in block for q in row["cells"]]
    left, top = (floor(min(d[j] for d in boxes)) for j in (0, 1))
    right, bottom = (ceil(max(d[j] for d in boxes)) for j in (2, 3))
    assert 0 <= left < right <= WIDTH and 0 <= top < bottom <= HEIGHT
    clip = dict(x=left, y=top, width=right - left, height=bottom - top)
    image = page.screenshot(clip=clip, animations="disabled")
    with Image.open(BytesIO(image)) as img:
        assert img.size == ((right - left) * SCALE, (bottom - top) * SCALE)
        screen = img.convert("L")

    def local(cell):
        box = [
            SCALE * (x - y) for x, y in zip(cell["box"], [left, top] * 2, strict=True)
        ]
        a, b, d, e = box
        assert 0 <= a < d <= screen.width and 0 <= b < e <= screen.height
        # Check inside each cell to avoid counting a table border as a visible contact.
        piece = screen.crop((ceil(a) + 4, ceil(b) + 4, floor(d) - 4, floor(e) - 4))
        lo, hi = piece.getextrema()
        assert hi - lo >= 45 and sum(piece.histogram()[: hi - 45]) > 15
        return {**cell, "box": box}

    venues = []
    for row in block:
        v = {role: local(cell) for role, cell in zip(FIELDS, row["cells"], strict=True)}
        assert (
            v["name"]["box"][2]
            <= v["address"]["box"][0]
            < v["address"]["box"][2]
            <= v["phone"]["box"][0]
        )
        assert not venues or venues[-1]["name"]["box"][3] <= v["name"]["box"][1]
        venues.append(dict(row=row["no"], **v))
    return dict(
        index=index,
        lang=desc["lang"],
        region=desc["region"],
        header=header,
        html=desc["page"]["body"],
        sha=c.digest(image),
        size=screen.size,
        clip=clip,
        rows=venues,
    ), image


def shot(pg, info, i):
    item = info["page"]
    url = item["url"]
    parts = {d["url"]: d for d in (item, *info["styles"])}
    used = set()

    def local(route):
        address = route.request.url
        d = parts.get(address)
        if not d:
            return route.abort()
        used.add(address)
        blob = c.check(source.target(address), d["body"]).read_bytes()
        return route.fulfill(
            status=200, body=blob, content_type="text/" + d["kind"] + "; charset=utf-8"
        )

    pg.route("**/*", local)
    try:
        pg.goto(url, wait_until="load")
        pg.evaluate("()=>document.fonts.ready.then(()=>true)")
        assert used == set(parts), used ^ set(parts)
        (rows,) = pg.evaluate(META)
        # Independent parse of each cell address and text, including hard line breaks.
        raw = BeautifulSoup(
            source.target(url).read_bytes(), "html.parser", from_encoding="utf-8"
        )
        original = raw.table.find_all("tr")
        assert len(rows) == len(original)

        def collapse(x):
            return "".join(x.split())

        for row, tr in zip(rows[1:], original[1:], strict=True):
            assert [collapse(x["text"]) for x in row["cells"]] == [
                collapse(x.get_text()) for x in tr.find_all(["th", "td"])
            ]
        result = []
        for header, items in blocks(rows, info["lang"]):
            for group in groups(items):
                result.append(picture(pg, group, info, i + len(result), header))
        return result
    finally:
        pg.unroute("**/*", local)


def main(pin):
    t, b, doc = s.begin("capture", "source", pin, CODE)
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
            pg = ctx.new_page()
            for page in doc["pages"]:
                for rec, img in shot(pg, page, len(cases)):
                    assert rec["index"] == len(cases) and rec["sha"] not in images
                    print(
                        rec["index"],
                        rec["lang"],
                        len(rec["rows"]),
                        rec["size"],
                        flush=True,
                    )
                    images[rec["sha"]] = img
                    cases.append(rec)
            ctx.close()
        finally:
            browser.close()

    n = Counter(r["lang"] for r in cases for _ in r["rows"])
    assert len(doc["pages"]) == 6 and min(n[lang] for lang in LABELS) >= 32
    addrs = {(p["lang"], p["region"], v["row"]) for p in cases for v in p["rows"]}
    assert len(addrs) == sum(n.values())
    assert len(
        {(p["lang"], v["name"]["text"]) for p in cases for v in p["rows"]}
    ) == len(addrs)
    files = {
        sha + ".png": c.install(s.W / (sha + ".png"), lambda f: f.write(img))
        for sha, img in images.items()
    }
    files[s.PAGES] = c.save(s.W / s.PAGES, cases)
    summary = [
        dict(
            index=p["index"],
            lang=p["lang"],
            region=p["region"],
            header=p["header"],
            sha=p["sha"],
            size=p["size"],
            rows=[v["row"] for v in p["rows"]],
        )
        for p in cases
    ]
    s.close(
        "capture",
        t,
        b,
        files,
        source=pin,
        counts=n,
        panels=summary,
        chromium=version,
        settings=dict(
            width=WIDTH, height=HEIGHT, scale=SCALE, js=False, locale="en-HK"
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
