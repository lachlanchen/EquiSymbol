"""Capture unedited two-column contact panels with the publisher's own typography.

The source HTML and styles are replayed locally. This avoids depending on
unrelated third-party scripts or images elsewhere on the same page.
"""

from io import BytesIO
import math
import sys
from urllib.parse import urlsplit
from PIL import Image
from playwright.sync_api import sync_playwright

from . import study as s, directory as d
from .study import c

WIDTH, HEIGHT, ZOOM = 1366, 2600, 2
DATA = "cards.json"
FIELDS = ["address", "phone", "fax", "email"]
QUERY = {
    "en": [
        "What is the full street address of the library?",
        "What is the library's telephone number?",
        "Which number should I use to send a fax?",
        "What is the library's email address?",
        "How many parking spaces are available?",
    ],
    "tc": [
        "這間圖書館的完整地址是甚麼？",
        "這間圖書館的電話號碼是甚麼？",
        "發送傳真應使用哪個號碼？",
        "圖書館的電子郵件地址是甚麼？",
        "有多少個停車位？",
    ],
}
ITEMS = r"""()=>{
 const area=document.querySelector('#info_tab_1 .contact');
 const title=area.previousElementSibling;
 const bounds=(el)=>{
 const r=el.getBoundingClientRect();
 return [r.left+scrollX,r.top+scrollY,r.right+scrollX,r.bottom+scrollY]};
 function item(el){
 const style=getComputedStyle(el);
 return {text:el.innerText.trim(),box:bounds(el),face:style.fontFamily,size:style.fontSize,weight:style.fontWeight};
 }
 const columns=Array.from(area.children).slice(0,2).map(node=>({
 box:bounds(node),
 fields:Array.from(node.querySelectorAll('h3')).map(h=>({label:item(h),value:item(h.nextElementSibling)}))}));
 return {title:item(title),columns,section:bounds(area),lang:document.documentElement.lang};
}"""


def cached(e):
    loc = d.location(urlsplit(e["url"]).path)
    return c.check(loc, e["sha"]).read_bytes()


def capture(pg, info, lang, id_):
    payload = cached(info)
    _, answer = d.values(d.html(payload), lang)
    styles = {x["url"]: cached(x) for x in info["styles"]}
    used = set()

    def replay(route):
        url = route.request.url
        if url == info["url"]:
            return route.fulfill(
                status=200, body=payload, content_type="text/html; charset=utf-8"
            )
        if url in styles:
            used.add(url)
            return route.fulfill(
                status=200, body=styles[url], content_type="text/css; charset=utf-8"
            )
        return route.abort()

    pg.route("**/*", replay)
    try:
        pg.goto(info["url"], wait_until="load")
        pg.evaluate("()=>document.fonts.ready.then(()=>true)")
        item = pg.evaluate(ITEMS)
        assert len(used) == len(styles)
        a, b = item["columns"]
        assert a["box"][2] <= b["box"][0] and len(a["fields"]) == len(b["fields"]) == 2
        data = a["fields"] + b["fields"]
        assert [
            "".join(i["label"]["text"].split()).strip(":：") for i in data
        ] == d.LABELS[lang]

        def shape(t):
            return "".join(t.split())

        assert [shape(i["value"]["text"]) for i in data] == [shape(x) for x in answer]
        # Take the union of the heading and the first contact row, without
        # drawing over any element or rearranging the two columns.
        boxes = [item["title"]["box"], a["box"], b["box"]]
        x = math.floor(min(v[0] for v in boxes))
        y = math.floor(min(v[1] for v in boxes))
        width = math.ceil(max(v[2] for v in boxes)) - x
        height = math.ceil(max(v[3] for v in boxes)) - y
        assert x >= 0 and y >= 0 and x + width <= WIDTH and y + height <= HEIGHT
        clip = dict(x=x, y=y, width=width, height=height)
        screen = pg.screenshot(clip=clip)
        pixels = Image.open(BytesIO(screen)).convert("RGB")
        assert pixels.size == (width * ZOOM, height * ZOOM)

        def local(box):
            loc = [ZOOM * (p - ([x, y] * 2)[i]) for i, p in enumerate(box)]
            assert (
                0 <= loc[0] < loc[2] <= pixels.width
                and 0 <= loc[1] < loc[3] <= pixels.height
            )
            return loc

        title = local(item["title"]["box"])
        fields = []
        for key, node in zip(FIELDS, data, strict=True):
            box = local(node["value"]["box"])
            token = pixels.crop(tuple(round(r) for r in box)).convert("L")
            low, hi = token.getextrema()
            assert hi - low > 45
            fields.append(
                dict(
                    field=key,
                    label=node["label"]["text"],
                    value=node["value"]["text"],
                    box=box,
                    label_box=local(node["label"]["box"]),
                )
            )
        assert all(
            "park" not in r["label"].lower() and "停車" not in r["label"]
            for r in fields
        )
        mark = c.digest(screen)
        d.put(s.W / "screens" / (mark + ".png"), screen)
        columns = [local(u["box"]) for u in (a, b)]
        typed = " ".join(
            [item["title"]["text"], *(f["label"] + " " + f["value"] for f in fields)]
        )
        return dict(
            id=id_,
            lang=lang,
            source=info,
            photo=mark,
            measured=item,
            clip=clip,
            size=list(pixels.size),
            title=title,
            fields=fields,
            columns=columns,
            typed=" ".join(typed.split()),
        )
    finally:
        pg.unroute("**/*", replay)


def main(pin):
    assert pin == s.DIRECTORY
    t, b = s.begin("screens", s.R / "directory.py", s.R / "capture.py")
    doc = c.read(s.W / "order.json", pin)
    cases = []
    assert len(doc["districts"]) == 18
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
            context = browser.new_context(
                viewport={"width": WIDTH, "height": HEIGHT},
                device_scale_factor=ZOOM,
                locale="en-HK",
                java_script_enabled=False,
                service_workers="block",
            )
            pg = context.new_page()
            pg.set_default_timeout(16000)
            for i, district in enumerate(doc["districts"]):
                if "library" not in district:
                    continue
                assert district["library"] not in d.EXCLUDED
                attempts = district["tried"]
                assert [v["link"] for v in attempts] == district["links"][
                    : len(attempts)
                ]
                assert attempts[-1]["link"] == district["library"]
                for j, lang in enumerate(d.LANGS):
                    r = capture(pg, district["editions"][lang], lang, f"{i:02d}-{lang}")
                    r["family"] = i
                    cases.append(r)
                    print(i, lang, r["size"], r["photo"][:10], flush=True)
            context.close()
        finally:
            browser.close()
    assert len({r["photo"] for r in cases}) == len(cases)
    files = {"order.json": pin, DATA: d.record(s.W / DATA, cases)}
    summary = []
    for r in cases:
        info = r["source"]
        summary.append(
            dict(
                id=r["id"],
                family=r["family"],
                lang=r["lang"],
                publisher=info["url"],
                retrieved=info["retrieved"],
                html=info["sha"],
                styles=[a["sha"] for a in info["styles"]],
                sha=r["photo"],
                size=r["size"],
                fields=[c.digest(v["value"]) for v in r["fields"]],
            )
        )
    s.finish(
        "screens",
        t,
        b,
        count=len(cases),
        districts=len(cases) // 2,
        eligible=len(cases) >= 24,
        browser=version,
        settings=dict(width=WIDTH, height=HEIGHT, scale=ZOOM, scripts=False),
        files=files,
        cases=summary,
        queries=QUERY,
        attempts=[dict(district=r["path"], tried=r["tried"]) for r in doc["districts"]],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
