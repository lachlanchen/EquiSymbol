"""Selected demonstrations with no source or answer tables in the reader."""

from collections import Counter
from base64 import b64decode
from io import BytesIO

from PIL import Image
from playwright.sync_api import sync_playwright
from radial.stream_folio import png, Glyph
from equisymbol.glyph_studio import serve, profile
from equisymbol.paired_stream import PairedStrip
from research.studio_ink.browser import capture, run, file, save
from research.written_numbers.check import audit
from research.visual_dialogue.common import digest
from . import examples


def keep(raw, assets, key):
    """Store the exact response, including any errors."""
    if raw is None:
        return None
    record = PairedStrip.loads(raw)
    assert record.eqr == raw
    assets[key + ".eqr"] = raw
    if len(record) == 1:
        picture = record.original.cells[0].original()
        assets[key + ".png"] = png(picture)
        with Image.open(BytesIO(assets[key + ".png"])) as back:
            assert back.convert("RGBA").tobytes() == picture.convert("RGBA").tobytes()
    return digest(raw)


def marks(app, assets):
    signed = []
    controls = []
    for lang, order, layout, photo, boxes, qs, empty in examples.marks():
        label = f"{lang}-{order}"
        raw = png(photo)
        assets[label + ".png"] = raw
        untouched = app.submit(photo, "read", layout=layout)
        examples.typed_check(untouched)
        at = tuple(untouched.report["candidates"])
        actual = tuple(untouched.report["picture"]["cuts"][j] for j in at)
        assert actual == tuple(boxes)
        saved = untouched.source.eqr
        packet = keep(saved, assets, label + "-source")
        assert app.submit(saved, "read").source.eqr == saved
        for k, question in enumerate(qs):
            result = app.submit(photo, "answer", question, layout=layout)
            examples.typed_check(result)
            assert result.source.eqr == saved
            assert result.report["candidates"] == list(at)
            assert result.citation.eqr == result.reply.eqr
            selected = result.report["writing"]["decision"]["index"]
            picked = PairedStrip.loads(result.reply.eqr)
            assert len(picked) == 1 and picked.reading == picked.original
            assert picked.reading.cells[0] == Glyph.from_image(
                photo.crop(boxes[selected])
            )
            assert selected == at.index(result.report["bounds"][0])
            assert result.report["writing"]["stop"] == "single_selection"
            restored = app.submit(saved, "answer", result.question.eqr, layout=layout)
            assert restored.source.eqr == saved and restored.report[
                "candidates"
            ] == list(at)
            assert restored.report["bounds"] == result.report["bounds"]
            assert (
                restored.reply.eqr
                == result.reply.eqr
                == app.submit(result.reply.eqr, "read").source.eqr
            )
            answer = keep(result.reply.eqr, assets, label + "-answer-" + str(k))
            signed.append(
                dict(
                    language=lang,
                    order=order,
                    layout=layout,
                    original=digest(raw),
                    reading=untouched.source.text,
                    source=packet,
                    locations=at,
                    boxes=boxes,
                    question=question,
                    target=k,
                    answer=answer,
                    selected=selected,
                    exact=selected == k,
                    index=at[selected],
                    reply_reopened=True,
                    source_reopened=True,
                )
            )
        if order == 0:
            missing = app.submit(empty, "answer", qs[0], layout=layout)
            assert missing.reply is None and missing.report["reason"] == "no_drawing"
            controls.append(dict(language=lang, source=digest(png(empty)), returned=0))
    assert len(signed) == 8
    return dict(answers=signed, exact=sum(m["exact"] for m in signed), plain=controls)


def calculations(app, assets):
    records = []
    for lang, (problem, goal) in examples.CALCULATIONS.items():
        for k in profile.WRITING:
            answer = app.submit(problem, k)
            examples.typed_check(answer)
            raw = answer.reply.eqr if answer.reply else None
            output = keep(raw, assets, k + "-" + lang)
            if raw:
                assert app.submit(raw, "read").source.eqr == raw
                assets[k + "-" + lang + ".png"] = png(answer.reply.proposed.picture)
            row = dict(
                text=answer.reply.text if answer.reply else "",
                stop=answer.report["writing"]["stop"],
            )
            called = audit(dict(answers={k: row}), k, goal)
            records.append(
                dict(
                    lang=lang,
                    question=problem,
                    reference=goal,
                    mode=k,
                    reply=output,
                    **row,
                    audit=called,
                )
            )
    return records


def verify_ink(pg, doc, selector, boxes):
    """Compare each actual canvas against the corresponding glyph in the model strip."""
    with Image.open(BytesIO(b64decode(doc))) as photo:
        for i, box in enumerate(boxes):
            element = pg.locator(selector).nth(i)
            element.wait_for()
            url = element.evaluate("(node)=>node.toDataURL()")
            with Image.open(BytesIO(b64decode(url.split(",", 1)[1]))) as test:
                want = photo.crop(box)
                assert (
                    want.size == test.size
                    and test.convert("RGBA").tobytes() == want.convert("RGBA").tobytes()
                )
    assert pg.locator(selector).count() == len(boxes)


def visit(pg, label, assets, signs, math, reading=False):
    result = {}
    if profile.DRAWINGS or reading:
        # Same two genuine forms and original questions in both viewport sizes.
        for lang in ["en", "zh"]:
            row = next(
                q
                for q in signs
                if q["language"] == lang and q["order"] == 0 and q["target"] == 0
            )
            pg.locator("#clear").click()
            pg.locator(
                '[data-mode="read"]' if reading else '[data-mode="answer"]'
            ).click()
            file(pg, "p", "seals.png", assets[lang + "-0.png"], "image/png")
            pg.locator("#layout").select_option(row["layout"])
            if not reading:
                pg.locator("#q-text").fill(row["question"])
            response = run(pg)
            pg.locator(".markList canvas").nth(1).wait_for()
            assert pg.locator(".markList canvas").count() == 2
            origin = response["source"]
            verify_ink(
                pg,
                origin["original"],
                ".markList canvas",
                [origin["ink_boxes"][i] for i in response["trace"]["candidates"]],
            )
            visible = response["source" if reading else "answer"]
            verify_ink(
                pg,
                visible["marks"],
                "#result .draft canvas",
                [
                    box
                    for letter, box in zip(
                        visible["text"], visible["read_boxes"], strict=True
                    )
                    if letter in ("\ufffc", "\ufffd")
                ],
            )
            saved = save(pg, "#result", visible)
            result[lang] = digest(saved)
            if reading:
                assert digest(saved) == row["source"]
            else:
                pg.locator("#location canvas").wait_for()
                assert b64decode(response["citation"]["packet"]) == saved
                assert response["source"]["sha"] == row["source"]
                assert response["trace"]["writing"]["index"] == row["index"]
                assert digest(saved) == row["answer"]
            capture(pg, assets, label + "-" + lang)
            pg.locator("#clear").click()
            pg.locator('[data-mode="read"]').click()
            file(pg, "p", "ink.eqr", saved)
            again = run(pg)
            assert b64decode(again["source"]["packet"]) == saved
    if math:
        for mode in profile.WRITING:
            ref = next(m for m in math if m["mode"] == mode and m["lang"] == "en")
            pg.locator("#clear").click()
            pg.locator('[data-mode="' + mode + '"]').click()
            pg.locator("#p-text").fill(ref["question"])
            response = run(pg)
            text = response["answer"]["text"] if response["answer"] else ""
            assert (
                text == ref["text"]
                and response["trace"]["writing"]["stop"] == ref["stop"]
            )
            result[mode] = ref["reply"]
            capture(pg, assets, label + "-" + mode)
            if ref["reply"]:
                saved = save(pg, "#result", response["answer"])
                assert digest(saved) == ref["reply"]
                pg.locator("#clear").click()
                pg.locator('[data-mode="read"]').click()
                file(pg, "p", "result.eqr", saved)
                assert b64decode(run(pg)["source"]["packet"]) == saved
    if profile.SPACES and not reading:
        pg.locator("#clear").click()
        pg.locator('[data-mode="answer"]').click()
        pg.locator("#layout").select_option("spaces")
        for key, photo in zip(["p", "q"], examples.latin(), strict=True):
            file(pg, key, key + ".png", png(photo), "image/png")
        data = run(pg)
        capture(pg, assets, label + "-vi")
        result["spacing"] = dict(
            answer=data["answer"]["text"] if data["answer"] else None,
            source=data["source"]["text"],
            question=data["question"]["text"],
        )
    return result


def browsers(app, assets, signs, numbers, reading=False):
    results = {}
    failures = []
    traffic = Counter()
    with serve.foreground(app) as host, sync_playwright() as player:
        origin = host.url + "/"
        br = player.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-extensions",
                "--disable-background-networking",
            ],
        )

        def record(req):
            traffic["local" if req.url.startswith(origin) else "external"] += 1

        try:
            version = br.version
            for label, w, h in [("desktop", 1360, 955), ("phone", 390, 846)]:
                pg = br.new_page(
                    viewport=dict(width=w, height=h),
                    locale="en" if label == "desktop" else "zh-CN",
                    accept_downloads=True,
                )
                pg.set_default_timeout(45000)
                pg.on("pageerror", lambda e: failures.append(str(e)[:120]))
                pg.on("request", record)
                pg.goto(origin)
                results[label] = visit(
                    pg, label, assets, signs, numbers, reading=reading
                )
                pg.close()
        finally:
            br.close()
    assert results["desktop"] == results["phone"] and not failures, failures
    assert traffic["local"] and traffic["external"] == 0
    return dict(
        displays=results,
        requests=traffic["local"],
        version=version,
        errors=0,
        external=0,
    )
