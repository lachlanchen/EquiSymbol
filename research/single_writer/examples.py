"""An altered date and actual replies from one visual writer."""

from radial.stream_folio import Folio, png
from equisymbol.paired_stream import PairedStrip
from research.studio_ink import cases
from research.glyph_studio import examples
from research.written_numbers import panel, check
from .compare import key, measured


def replace(packet, at, tile):
    before, new = map(PairedStrip.loads, (packet, tile))
    if len(new) != 1 or not 0 <= at < len(before):
        raise ValueError("One site and one glyph required")

    def plane(a, b):
        return Folio(a.cells[:at] + b.cells + a.cells[at + 1 :])

    return PairedStrip(
        plane(before.original, new.original), plane(before.reading, new.reading)
    ).eqr


def ended(answer):
    return measured(answer)["stop"]


def snapshot(app, assets, name, out):
    from collections import Counter
    from research.glyph_studio.individual import reopen

    log = Counter()
    answer = out.reply
    for part, doc in [
        ("source", out.source),
        ("question", out.question),
        ("answer", answer),
        ("citation", getattr(out, "citation", None)),
    ]:
        if doc:
            opened = reopen(
                doc.eqr,
                doc.record["eqr_sha256"],
                log,
                source=part in ("source", "question"),
            )
            assert len(opened) == doc.record["count"]
            stem = name + "-" + part
            assert stem + ".eqr" not in assets
            assets[stem + ".eqr"] = doc.eqr
            assets[stem + ".png"] = png(doc.proposed.picture)
    if answer:
        restored = app.submit(answer.eqr, "read")
        assert restored.source.eqr == answer.eqr
    return dict(
        input=key(out.source, photographed=True),
        packet_checks=dict(log),
        page=out.source.text,
        question=out.question.text if out.question else None,
        answer=key(answer),
        text=answer.text if answer else "",
        stop=ended(out),
        status=out.report.get("status"),
        citation=key(getattr(out, "citation", None)),
    )


def material(assets):
    from equisymbol.letter_parts.port import show_pair

    faces = panel.fonts()

    def draw(name, which, lang, word):
        if word is None:
            return None
        name = name + "-" + which + ".png"
        value, _ = panel.picture(word, faces[lang], lang)
        if name in assets:
            assert assets[name] == value
        assets[name] = value
        return examples.picture(value)

    for i, (p, q) in enumerate(cases.NOTICE[:2]):
        name = "notice" + str(i)
        lang = ("en", "zh")[i]
        yield (
            name,
            "answer",
            p,
            q,
            None,
            draw(name, "page", lang, p),
            draw(name, "ask", lang, q),
        )
    for lang, (p, digit) in examples.CALCULATIONS.items():
        for mode in ("work", "number"):
            name = mode + "-" + lang
            yield name, mode, p, None, digit, draw(name, "page", lang, p), None
    source = cases.s.prior(cases.s.WRITE, "desktop-source.eqr")
    written = show_pair(source, "stream", None)
    yield (
        "translate",
        "translate",
        written.text,
        None,
        None,
        draw("translate", "page", "en", written.text),
        None,
    )


def digits(r):
    if r is None:
        return None
    return r.proposed.description["ids"]


def run(app, assets):
    rows = {}
    date = None
    for name, mode, p, q, goal, photo, ask in material(assets):
        typed = app.submit(p, mode, q)
        ids = app.submit(digits(typed.source), mode, digits(typed.question))
        by_packet = app.submit(
            typed.source.eqr, mode, typed.question.eqr if typed.question else None
        )
        camera = app.submit(photo, mode, ask)
        again = app.submit(
            camera.source.eqr, mode, camera.question.eqr if camera.question else None
        )
        assert measured(typed) == measured(by_packet)
        assert measured(camera) == measured(again)
        item = dict(
            typed=snapshot(app, assets, name + "-text", typed),
            picture=snapshot(app, assets, name + "-picture", camera),
            tokens=snapshot(app, assets, name + "-tokens", ids),
            replay=True,
            tokens_agree=key(typed.reply) == key(ids.reply)
            and ended(typed) == ended(ids),
        )
        if mode in ("work", "number"):
            item["target"] = goal
            for route in ("typed", "picture", "tokens"):
                r = item[route]
                r["audit"] = check.audit(
                    {"answers": {mode: dict(text=r["text"], stop=r["stop"][0])}},
                    mode,
                    goal,
                )
        if mode == "translate":
            kept = app.submit(cases.s.prior(cases.s.WRITE, "desktop-source.eqr"), mode)
            item["prior_input"] = snapshot(app, assets, "prior", kept)
        if name == "notice0":
            date = typed
        rows[name] = item
    assert date is not None
    payload = date.source.eqr
    glyph = app.submit("1", "read")
    slot = date.source.text.index("30 July") + 1
    corrected = replace(payload, slot, glyph.source.eqr)
    update = app.submit(corrected, "answer", date.question.eqr)
    assert update.source.text == date.source.text.replace("30 July", "31 July")
    result = snapshot(app, assets, "edit", update)
    result["position"] = slot
    result["follows"] = bool(
        date.reply and "30 July" in date.reply.text and "31 July" in result["text"]
    )
    previous = date.reply or update.reply
    follow = None
    if not previous:
        previous = next(
            (v["typed"] for v in rows.values() if v["typed"]["answer"]), None
        )
        if previous:
            prior = next(
                raw
                for k, raw in assets.items()
                if k.endswith("-answer.eqr")
                and cases.s.c.digest(raw) == previous["answer"]
            )
    else:
        prior = previous.eqr
    if previous:
        answer = app.submit(prior, "answer", "Which date appears in the response?")
        assert answer.source.eqr == prior
        follow = snapshot(app, assets, "second", answer)
    return dict(rows=rows, edit=result, follow=follow)
