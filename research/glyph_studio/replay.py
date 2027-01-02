"""Match the first archived questions and all corresponding original pixels.

No model gets a reference answer. No article text or identifying output is
written into the public record. Each comparison specifies the prior hash tree.
"""

from collections import Counter
from zipfile import ZipFile

from research.ink_in_context import compose
from research.marked_paragraphs import study as marks, capture, freeze
from research.reading_spaces import study as gap, replies
from research.written_numbers import study as calc, emit, panel
from research.visual_dialogue import common as c
from . import examples, individual as audit


def compare(stream, key, stats, what):
    stats[what + "_total"] += 1
    if stream is None:
        ok = key is None
    else:
        raw = stream.eqr
        ok = c.digest(raw) == key
        if ok:
            audit.reopen(raw, key, Counter(), source=what == "input")
    stats[what + "_same"] += int(ok)
    return ok


def first(rows, key, n=2):
    count = Counter()
    for row in rows:
        group = row[key]
        count[group] += 1
        if count[group] <= n:
            yield row


def boundaries(app, pin):
    check = gap.read("check", pin)
    score = gap.read("result", check["result"])
    assert score["decision"]["application"]
    open_ = gap.read("reopen", score["reopen"])
    paper = gap.read("capture", open_["capture"])
    print_ = gap.read("print", paper["print"])
    rows = gap.read("population", print_["population"])
    answers = gap.read("replies", open_["answers"])
    assert (
        answers["capture"] == open_["capture"]
        and print_["population"] == open_["population"]
    )
    fit = gap.read("fit", paper["fit"])
    from equisymbol.glyph_studio import profile

    assert profile.SPACES == (
        fit["files"]["gaps.safetensors"],
        fit["peak"]["limit"],
        fit["gaps"]["limit"],
    )
    sample = list(first(gap.rows(rows, "requests.gz"), "lang"))
    assert len(sample) == 6
    index = {(d["rank"], d["face"]): d for d in gap.rows(print_, "photos.gz")}
    records = list(gap.rows(answers, replies.DECISIONS))
    row_ids = {
        (r["rank"], r["face"]): i for i, r in enumerate(records) if r["mode"] == "gaps"
    }
    live = {}
    dec = {(d["rank"], d["face"]): d for d in records if d["mode"] == "gaps"}
    stats = Counter()
    with ZipFile(gap.file(print_, "print.zip")) as media:
        for e in sample:
            for face in replies.FACE:
                key = e["rank"], face
                d = index[key]
                prior = dec[key]
                stats["scheduled"] += 1
                if prior["missing"]:
                    stats["missing"] += 1
                    continue
                p, q = [
                    examples.picture(panel.contents(media, d[t], "png"))
                    for t in ("p", "q")
                ]
                result = app.submit(p, "answer", q, layout="spaces")
                examples.typed_check(result)
                assert audit.equal(result.source, prior["p"]) and audit.equal(
                    result.question, prior["q"]
                )
                live[row_ids[key]] = audit.quotation(result)
                ans = prior["reply"]
                stop = result.report["writing"]["stop"] == ans["stop"]
                bounds = result.report["bounds"] == ans["interval"]
                stats["same"] += int(
                    all(
                        [
                            compare(result.source, prior["p"], stats, "picture"),
                            compare(result.question, prior["q"], stats, "question"),
                            compare(result.reply, ans["packet"], stats, "writing"),
                            compare(result.citation, ans["quote"], stats, "citation"),
                            stop,
                            bounds,
                        ]
                    )
                )
    assert stats["scheduled"] == 12
    verified = audit.spaced(app, paper, records, live)
    return dict(pass_all=stats["same"] == 12, counts=stats, shape=verified)


def calculations(app, pin):
    check = calc.read("check", pin)
    score = calc.read("result", check["result"])
    open_ = calc.read("reopen", score["reopen"])
    calls = calc.read("emit", open_["emit"])
    data = calc.read("panel", open_["panel"])
    assert calls["panel"] == open_["panel"]
    from equisymbol.glyph_studio import profile

    cameras = calc.read("observe", calls["observe"])
    records = [d for d in calc.rows(calls, emit.REPLIES) if d["model"] == "trained"]
    row_ids = {(r["key"], r["view"]): i for i, r in enumerate(records)}
    live = {k: {} for k in ("work", "number")}
    index = {(d["key"], d["view"]): d for d in records}
    tasks = list(first(calc.rows(data, panel.QUESTIONS), "corpus"))
    assert len(tasks) == 6 and len(index) == 1800
    stats = {k: Counter() for k in ("work", "number")}
    with ZipFile(calc.file(data, panel.PIXELS)) as photos:
        for d in tasks:
            assert c.digest(d["text"]) == d["source"]
            for view in ("typed", "picture"):
                prior = index[d["key"], view]
                for k, cnt in stats.items():
                    cnt["scheduled"] += 1
                    if prior["status"] != "ready":
                        cnt["missing"] += 1
                        continue
                    field = (
                        d["text"]
                        if view == "typed"
                        else examples.picture(
                            panel.contents(photos, d["picture"], "png")
                        )
                    )
                    reply = app.submit(field, k)
                    assert reply.report["parameters"] == profile.WRITING[k]
                    assert audit.equal(reply.source, prior["packet"])
                    audit.check_ink(reply, cnt)
                    live[k][row_ids[d["key"], view]] = audit.written(reply)
                    issued = reply.report["writing"]
                    ans = prior["answers"][k]
                    stop = issued["stop"] == ans["stop"]
                    eq = (reply.reply.text if reply.reply else "") == ans["text"]
                    trace = all(
                        list(issued[m]) == ans[m] for m in ("actions", "widths")
                    )
                    cnt["stop"] += int(stop)
                    cnt["path"] += int(trace)
                    cnt["same"] += int(
                        all(
                            [
                                compare(reply.source, prior["packet"], cnt, "input"),
                                compare(reply.reply, ans["output"], cnt, "writing"),
                                stop,
                                trace,
                                eq,
                            ]
                        )
                    )
    assert all(v["scheduled"] == 12 for v in stats.values())
    return dict(
        pass_all=all(v["same"] == 12 for v in stats.values()),
        counts=stats,
        shape=audit.arithmetic(app, cameras, records, live),
    )


def illustrations(app, pin):
    check = marks.read("check", pin)
    score = marks.read("result", check["result"])
    open_ = marks.read("reopen", score["reopen"])
    written = marks.read("freeze", open_["freeze"])
    model = marks.read("fit", written["fit"])
    assert model["files"]["pair.npz"] == app.digest
    doc = marks.read("capture", written["capture"])
    photos = {
        (r["n"], r["role"]): r
        for r in marks.rows(doc, capture.DOC)
        if r["role"] != "fit"
    }
    answers = {(r["n"], r["role"]): r for r in marks.rows(written, freeze.OUT)}
    stats = {k: Counter() for k in ("two", "four")}
    rows = capture.inputs()
    assert len(photos) == 1782 and len(answers) == 1188
    drifts = []
    live = {}
    for kind, cnt in stats.items():
        with compose.archive(
            marks.SOURCE, "two" if kind == "two" else "four.zip"
        ) as media:
            for i, row in enumerate(rows):
                if row["source"] != kind:
                    continue
                if cnt["pages"] >= 2:
                    break
                if not all(
                    photos[i, r]["status"] == "usable" and all(photos[i, r]["queries"])
                    for r in marks.VIEWS
                ):
                    cnt["skipped"] += 1
                    continue
                cnt["pages"] += 1
                for view in ("plain", *marks.VIEWS):
                    raw = compose.get(media, row["views"][view], old=kind == "two")
                    original = examples.picture(raw)
                    record = photos[i, view]
                    assert c.digest(raw) == record["png"]
                    layout = "arthan" if row["lang"] == "zh" else "artlatin"
                    if view == "plain":
                        from equisymbol.marked_paragraphs import page
                        from equisymbol.visual_dialogue.ink_slots import locate

                        observed = locate(page.detector(), original)
                        assert [list(a.box) for a in observed] == record["proposals"]
                        cnt["plain_checked"] += 1
                        cnt["false_alarm"] += int(bool(observed))
                        if not observed:
                            z = app.submit(
                                original, "answer", row["asks"][0], layout=layout
                            )
                            assert (
                                z.reply is None
                                and z.report["writing"]["stop"] == "no_drawing"
                            )
                            cnt["abstained"] += 1
                        continue
                    for j, q in enumerate(row["asks"]):
                        ref = answers[i, view]["arms"]["pair"][j]
                        assert ref["status"] == "selected"
                        z = app.submit(original, "answer", q, layout=layout)
                        examples.typed_check(z)
                        t = z.report
                        assert t["candidates"] == record["positions"]
                        assert [
                            list(x) if x else None for x in t["picture"]["cuts"]
                        ] == record["cuts"]
                        choice = t["writing"]["decision"]
                        assert audit.equal(z.source, ref["source"]) and audit.equal(
                            z.question, ref["question"]
                        )
                        active = choice["index"]
                        place = record["positions"][active]
                        assert t["bounds"] == [place, place + 1] and t["writing"][
                            "intervals"
                        ] == [t["bounds"]]
                        assert z.reply.eqr == z.citation.eqr
                        live[i, view, j] = (
                            (active,),
                            place,
                            audit.output(z.reply),
                            t["writing"]["stop"],
                        )
                        numeric = max(
                            abs(a - b)
                            for a, b in zip(
                                choice["values"], ref["values"], strict=True
                            )
                        )
                        drifts.append(numeric)
                        cnt["requests"] += 1
                        cnt["same"] += int(
                            all(
                                [
                                    compare(z.source, ref["source"], cnt, "picture"),
                                    compare(
                                        z.question, ref["question"], cnt, "question"
                                    ),
                                    compare(z.reply, ref["reply"], cnt, "reply"),
                                    compare(z.citation, ref["reply"], cnt, "citation"),
                                    len(z.report["writing"]["intervals"]) == 1,
                                    choice["index"] == ref["index"],
                                    t["bounds"]
                                    == [ref["position"], ref["position"] + 1],
                                    list(t["picture"]["cuts"][ref["position"]])
                                    == ref["box"]["rect"],
                                ]
                            )
                        )
        assert cnt["requests"] == 8 and cnt["plain_checked"] == 2
    return dict(
        pass_all=all(v["same"] == 8 for v in stats.values()),
        counts=stats,
        max_logit_difference=max(drifts),
        shape=audit.drawings(app, doc, answers, live),
    )
