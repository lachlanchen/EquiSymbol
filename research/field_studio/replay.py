"""Reissue fixed protected inputs via the local single-user desk. No target loader."""

from collections import Counter
from zipfile import ZipFile
from time import perf_counter

from equisymbol.paired_stream import PairedStrip
from research.glyph_studio.examples import picture
from research.visual_dialogue import common as c


def packet(doc):
    if doc is None:
        return None
    raw = doc.eqr
    strip = PairedStrip.loads(raw)
    assert len(strip) == doc.record["count"]
    assert c.digest(raw) == doc.record["eqr_sha256"]
    return c.digest(raw)


def state(result):
    trace = result.report
    action = trace["operation"]
    selected = packet(result.reply)
    final = trace["writing"]["stop"]
    row = dict(source=packet(result.source), decision=selected, stop=final)
    if action == "paths":
        tab = trace["extra"]
        pick = tab["index"]
        chain = tab["paths"]
        assert len(chain) == 9 and chain[pick]["packet"] == selected
        assert chain[pick]["stop"] == final
        row.update(index=pick, chain=[(x["packet"], x["stop"]) for x in chain])
    return row


def expected(action, record):
    if action == "recall":
        a = record["answers"].get("ask")
        if not a:
            return None
        return dict(source=record["packet"], decision=a["output"], stop=a["stop"])
    if not record["paths"]:
        return None
    at = record["choice"]["index"]
    a = record["paths"][at]
    return dict(
        source=record["view"],
        decision=a["output"],
        stop=a["stop"],
        index=at,
        chain=[(x["output"], x["stop"]) for x in record["paths"]],
    )


def compare(target, current):
    if target is None or current is None:
        return dict(unavailable=True)
    return dict(
        unavailable=False,
        source=target["source"] == current["source"],
        path=target.get("index") == current.get("index"),
        output=target["decision"] == current["decision"],
        stop=target["stop"] == current["stop"],
        path_strips=sum(
            a[0] == b[0]
            for a, b in zip(
                target.get("chain", []), current.get("chain", []), strict=True
            )
        ),
        path_stops=sum(
            a[1] == b[1]
            for a, b in zip(
                target.get("chain", []), current.get("chain", []), strict=True
            )
        ),
        all_same=current == target,
    )


def first(rows, langs, unit):
    retained = Counter()
    selected = []
    used = []
    for i, row in enumerate(rows):
        corpus = row["corpus"]
        assert corpus in langs
        if unit == "recall":
            g = row["group"]
            if g not in used and len(used) < 4:
                used.append(g)
            if g not in used:
                continue
        elif retained[corpus] >= 4:
            continue
        selected.append((i, row))
        retained[corpus] += 1
    assert retained == Counter({k: 4 for k in langs})
    if unit == "recall":
        assert len(used) == 4
        assert Counter((r["group"], r["corpus"]) for _, r in selected) == Counter(
            (g, k) for g in used for k in langs
        )
    return selected


def protected(host, action, pin):
    if action == "recall":
        from research.direct_questions import study as s, emit, panel
    else:
        assert action == "paths"
        from research.calculation_paths import study as s, emit, panel
    doc = s.read("emit", pin)
    source = s.read("panel", doc["panel"])
    items = first(s.rows(source, panel.QUESTIONS), s.LANGS, action)
    index = {}
    for r in s.rows(doc, emit.REPLIES):
        if action == "recall" and r["model"] != "trained":
            continue
        key = (r["key"], r["view"] if action == "recall" else "picture")
        assert key not in index
        index[key] = r
    rows = []
    totals = {}
    with ZipFile(s.file(source, panel.PIXELS)) as media:
        for ordinal, req in items:
            labels = ("typed", "picture") if action == "recall" else ("picture",)
            for view in labels:
                started = perf_counter()
                r = index[req["key"], view]
                if action == "paths":
                    assert r["ordinal"] == ordinal
                target = expected(action, r)
                raw = (
                    req["text"]
                    if view == "typed"
                    else (
                        picture(panel.contents(media, req["picture"], "png"))
                        if req["picture"]
                        else None
                    )
                )
                out = again = None
                problem = None
                if raw is not None:
                    setting = dict(ordinal=ordinal if action == "paths" else 0)
                    try:
                        reply = host.submit(raw, action, **setting)
                    except ValueError as e:
                        if target is not None:
                            raise
                        problem = c.digest(str(e).encode())
                    else:
                        out = state(reply)
                        if action == "recall":
                            again = state(host.submit(reply.source.eqr, action))
                            if again != out:
                                raise RuntimeError("Direct repeat drift")
                change = compare(target, out)
                sums = totals.setdefault(view, Counter())
                sums.update(
                    requests=1,
                    reissued=int(again is not None),
                    returned=int(out is not None),
                    scheduled=int(target is not None),
                )
                sums.update(change)
                rows.append(
                    dict(
                        action=action,
                        ordinal=ordinal,
                        view=view,
                        expected=target,
                        actual=out,
                        reissue=again,
                        change=change,
                        failed=problem,
                        elapsed=perf_counter() - started,
                    )
                )
    return totals, rows


def paragraphs(host, pin):
    from research.mixed_quotes import study as s
    from research.mixed_quotes.examples import pages, identity

    doc = s.read("application", pin)
    assert doc["eligible"]
    comparison = {r["name"]: r for r in doc["notices"]}
    tally = Counter()
    for lang, i, photo, boxes, queries, day in pages():
        for j, q in enumerate(queries):
            r = comparison.pop(f"{lang}-{i}-{j}")
            response = host.submit(photo, "answer", q, layout="paragraph")
            current = identity(response)
            from json import loads, dumps

            assert loads(dumps(current)) == {k: r[k] for k in current}
            again = host.submit(
                response.source.eqr, "answer", response.question.eqr, layout="paragraph"
            )
            assert identity(again) == current
            for item in (response, again):
                for doc in (item.source, item.question, item.reply, item.citation):
                    packet(doc)
            tally.update(
                submitted=1,
                expected=1,
                cited=int(current["citation"] is not None),
                repeated=1,
                matched=int(r["exact"]),
            )
    assert not comparison and tally["submitted"] == 8
    return tally
