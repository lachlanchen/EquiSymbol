"""Illustrate the difference between selecting a name and the sign beside it."""

from collections import Counter
from base64 import b64decode
from playwright.sync_api import sync_playwright
from radial.stream_folio import png
from equisymbol.mixed_quotes import interface
from equisymbol.visual_dialogue.ink_slots import grey
from equisymbol.paired_stream import PairedStrip
from research.studio_ink import study
from research.studio_ink.browser import file, run, save, capture
from research.glyph_studio.public import keep
from research.glyph_studio.examples import typed_check
from research.ink_in_context import press
from .grade import compact
from .study import c

ENTRANCE = {
    "en": (
        "The seal at the north gate is {1}. The gate opens on Monday. The seal at the south gate is {2}. The south gate opens on Friday.",
        (
            "What is the seal at the north gate?",
            "On which day does the north gate open?",
        ),
        ("Monday", "Friday"),
    ),
    "zh": (
        "北門的印記為{1}，北門於星期一開放。南門的印記為{2}，南門於星期五開放。",
        ("北門的印記是什麼？", "北門在星期幾開放？"),
        ("星期一", "星期五"),
    ),
}


def pages():
    tiles = [press.stroke(grey(g.original()), 24) for g in study.drawings()]
    assert len(tiles) == 2 and all(t is not None for t in tiles)
    for lang, (text, questions, days) in ENTRANCE.items():
        spans = [(text.index(x), text.index(x) + 3) for x in ("{1}", "{2}")]
        assert len(days[0]) == len(days[1])
        for i, order in enumerate([tiles, tiles[::-1]]):
            page = (
                text
                if i == 0
                else text.replace(days[0], "@")
                .replace(days[1], days[0])
                .replace("@", days[1])
            )
            doc = dict(page=page, key=c.digest(text), lang=lang)
            image, loc = press.compose(doc, spans, order, False)
            yield lang, i, image, loc, questions, days[i]


def identity(v):
    def tag(x):
        return c.digest(x.eqr) if x else None

    return dict(
        page=tag(v.source),
        question=tag(v.question),
        answer=tag(v.reply),
        citation=tag(v.citation),
        status=v.report["status"],
        bound=v.report.get("bounds"),
        stop=v.report["writing"]["stop"],
        route=v.report["branch"],
    )


def target(v, key, day, box, photo):
    if not v.reply or v.report["status"] != "answer" or not v.citation:
        return False
    if key == 1:
        return v.report["writing"]["stop"] == "eos" and compact(
            v.reply.text
        ) == compact(day)
    pair = PairedStrip.loads(v.reply.eqr)
    a, b = v.report["bounds"]
    pos = v.report["picture"]["cuts"][a]
    return bool(
        b == a + 1
        and pos
        and tuple(pos) == tuple(box)
        and len(pair) == 1
        and pair.reading == pair.original
        and v.reply.eqr == v.citation.eqr
        and pair.original.cells[0].original().convert("RGBA").tobytes()
        == photo.crop(box).convert("RGBA").tobytes()
    )


def question_image(lang, q):
    return press.compose(dict(page=q, key=c.digest(q), lang=lang), [], [], False)[0]


def demo(engine, assets):
    rows = []
    signs = {}
    for lang, i, photo, boxes, questions, day in pages():
        stem = f"{lang}-{i}"
        assets[stem + ".png"] = png(photo)
        for j, q in enumerate(questions):
            name = stem + "-" + str(j)
            answer = engine.submit(photo, "answer", q)
            typed_check(answer)
            summary = identity(answer)
            yes = target(answer, j, day, boxes[0], photo)
            reopened = engine.submit(answer.source.eqr, "answer", answer.question.eqr)
            again = identity(reopened)
            for tag, doc in (
                ("source", answer.source),
                ("question", answer.question),
                ("answer", answer.reply),
                ("citation", answer.citation),
            ):
                if doc:
                    keep(doc.eqr, assets, name + "-" + tag)
            item = dict(
                name=name,
                language=lang,
                version=i,
                ask=q,
                exact=yes,
                repeat=again == summary,
                wanted=day if j else list(boxes[0]),
                type="drawing" if j == 0 else "day",
                text=answer.reply.text if answer.reply else "",
                seconds=answer.report["seconds"],
                reader=answer.report["reader"],
                actions=answer.report["scores"],
                **summary,
            )
            if i == 0:
                question = question_image(lang, q)
                assets[name + "-question.png"] = png(question)
                other = engine.submit(photo, "answer", question)
                typed_check(other)
                item.update(
                    photographed_question=dict(
                        exact=target(other, j, day, boxes[0], photo), **identity(other)
                    )
                )
                named = ENTRANCE[lang][0].replace("{1}", "A").replace("{2}", "B")
                given = engine.submit(named, "answer", q)
                typed_check(given)
                assert (
                    not given.report.get("picture") and given.report["candidates"] == []
                )
                item["typed"] = dict(
                    exact=bool(
                        given.reply
                        and given.report["status"] == "answer"
                        and compact(given.reply.text)
                        == ("A" if j == 0 else compact(day))
                    ),
                    **identity(given),
                )
                signs[lang, j] = item
            rows.append(item)
    return rows, signs


def visit(pg, screen, assets, signs):
    result = {}
    for lang in ("en", "zh"):
        for j in (0, 1):
            tag = lang + "-" + str(j)
            answer = signs[lang, j]
            pg.locator("#clear").click()
            pg.locator('[data-mode="answer"]').click()
            file(pg, "p", "notice.png", assets[lang + "-0.png"], "image/png")
            pg.locator("#layout").select_option("paragraph")
            pg.locator("#q-text").fill(answer["ask"])
            response = run(pg)
            pg.locator("#mixed-decision").wait_for()
            assert response["trace"]["branch"] == answer["route"]
            assert response["source"]["sha"] == answer["page"]
            assert response["question"]["sha"] == answer["question"]
            if response["answer"]:
                pg.locator("#location canvas").wait_for()
                data = save(pg, "#result", response["answer"])
                assert (
                    c.digest(data) == answer["answer"]
                    and c.digest(b64decode(response["citation"]["packet"]))
                    == answer["citation"]
                )
                assert PairedStrip.loads(data).eqr == data
            else:
                assert answer["answer"] is answer["citation"] is None
            capture(pg, assets, screen + "-" + tag)
            result[tag] = answer["answer"]
    return result


def browsers(engine, assets, signs):
    out = {}
    errors = []
    requests = Counter()
    with interface.foreground(engine) as host, sync_playwright() as player:
        origin = host.url + "/"
        br = player.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-extensions",
                "--disable-background-networking",
            ],
        )
        try:
            for tag, w, h in (("desktop", 1360, 955), ("phone", 390, 846)):
                pg = br.new_page(
                    viewport=dict(width=w, height=h),
                    locale="en" if tag == "desktop" else "zh-CN",
                    accept_downloads=True,
                )
                pg.set_default_timeout(30000)
                pg.on("pageerror", lambda x: errors.append(str(x)[:110]))
                pg.on(
                    "request",
                    lambda req: requests.update(
                        ["local" if req.url.startswith(origin) else "other"]
                    ),
                )
                pg.goto(origin)
                out[tag] = visit(pg, tag, assets, signs)
                pg.close()
        finally:
            br.close()
    assert (
        out["desktop"] == out["phone"] and not errors and not requests["other"]
    ), errors
    return dict(displays=out, requests=requests, errors=len(errors), version=br.version)
