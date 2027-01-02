"""Public notices and calculation checks for a single loaded language model."""

from time import perf_counter

from radial.stream_folio import png
from research.field_studio.replay import packet
from research.ready_studio.workspace import NOTICES

SKY = [
    ("en", "What is the largest planet in the Solar System?", "Jupiter"),
    ("zh", "太阳系中最大的行星是哪一颗？", "木星"),
    ("tw", "太陽系中最大的行星是哪一顆？", "木星"),
]


def inputs(modes, assets):
    from research.single_writer.examples import material
    from research.mixed_quotes.examples import pages

    for name, op, source, question, target, *other in material({}):
        if op == "number":
            continue
        if op == "answer":
            assert NOTICES[int(name[-1])] == (source, question)
        yield name, dict(operation=op, text=source, q=question, target=target)
        if op == "work" and modes.paths:
            yield (
                name.replace("work-", "solutions-"),
                dict(operation="paths", text=source, q=None, target=target),
            )
    if modes.direct:
        for code, line, target in SKY:
            yield (
                "planet-" + code,
                dict(operation="recall", text=line, q=None, target=target),
            )
    if modes.mixed:
        for lang, i, photo, boxes, questions, day in pages():
            if (lang, i) in [("en", 0), ("zh", 0)]:
                key = "ink-" + lang + ".png"
                assets[key] = png(photo)
                for j, q in enumerate(questions):
                    yield (
                        "ink-" + lang + "-" + str(j),
                        dict(operation="answer", layout="paragraph", image=key, q=q),
                    )


def outputs(app, tasks, host, assets):
    from research.glyph_studio.examples import picture
    from research.phrase_ink.learn import signature

    out = {}
    for k, record in tasks.items():
        request = (
            picture(assets[record["image"]]) if "image" in record else record["text"]
        )
        start = perf_counter()
        item = app.submit(
            request,
            record["operation"],
            record["q"],
            layout=record.get("layout", "rows"),
        )
        t = perf_counter() - start
        status = item.report["status"]
        op = record["operation"]
        assert op == item.report["operation"]
        user = dict(
            source=packet(item.source),
            question=packet(item.question),
            citation=packet(getattr(item, "citation", None)),
            answer=packet(item.reply),
        )
        if item.reply:
            assets[k + ".eqr"] = item.reply.eqr
            assets[k + ".png"] = png(item.reply.proposed.picture)
        reply = item.reply.text if item.reply else ""
        path = item.report.get("writing", {})
        value = dict(
            **record,
            **user,
            seconds=t,
            response=reply,
            status=status,
            stop=path.get("stop"),
            route=item.report.get("branch"),
            parameters=item.report.get("parameters"),
            update=host.tasks.current,
            signature=signature(host.standard.net),
        )
        if op == "recall":
            check_direct(value, app.enabled)
            value.update(whole=status == "answer" and reply == record["target"])
        if op == "paths":
            table = item.report["extra"]
            selected = table["paths"][table["index"]]
            assert item.report["parameters"] and selected["text"] == reply
            assert (
                value["answer"] == selected["packet"]
                and value["stop"] == selected["stop"]
            )
            assert table["ordinal"] == 0
            value.update(choice=table)
        out[k] = value
    return out


def check_direct(value, modes):
    """The serialized file contains a header. Its digest differs from the tensor signature."""
    if not (
        modes.direct
        and value["parameters"] == modes.direct_file
        and value["signature"] == modes.direct_state
        and value["update"] == "ask"
    ):
        raise ValueError("Unexpected short-answer checkpoint or loaded state")


def prior(host):
    from research.glyph_studio.examples import CALCULATIONS
    from research.phrase_ink.learn import signature

    rows = {}
    for page, op, q in (
        (NOTICES[0][0], "answer", NOTICES[0][1]),
        (CALCULATIONS["en"][0], "work", None),
    ):
        call = host.submit(page, op, q)
        top = host.ready.app.app.base
        rec = call.report
        values = dict(
            source=packet(call.source),
            question=packet(call.question),
            chosen=packet(call.reply),
            citation=packet(getattr(call, "citation", None)),
            status=rec["status"],
            stop=rec["writing"]["stop"],
            bounds=rec.get("bounds"),
            active=top.tasks.current,
            signature=signature(top.standard.net),
        )
        assert values["active"] == ("reader" if op == "answer" else "work")
        assert values["chosen"] and values["stop"] == "eos"
        rows[op] = values
    return rows
