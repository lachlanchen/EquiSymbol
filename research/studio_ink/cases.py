"""Check source identity before scoring any application answers."""

from equisymbol.paired_stream import PairedStrip
from equisymbol.studio_ink import strip
from research.answer_runs.browser import NOTICE
from . import study as s

TOUR = "Where does the afternoon tour start?"
MESSAGE = "The seal at the north gate is {1}. The seal at the south gate is {2}."
ASK = ("What is the seal at the north gate?", "What is the seal at the south gate?")
EXCHANGE = "Press {1} twice, then press {2}."


def compare(doc, ref):
    if ref is None:
        assert doc is None
        return None
    assert doc is not None
    assert PairedStrip.loads(doc.eqr) == PairedStrip.loads(ref)
    return dict(
        bytes=doc.eqr == ref, cells=doc.record["count"], sha=s.c.digest(doc.eqr)
    )


def old(reference, prefix, key):
    name = prefix + "-" + key + ".eqr"
    meta = s.c.read(s.browser(reference))
    return (
        s.prior(reference, name)
        if name in meta.get("assets", meta.get("payload"))
        else None
    )


def check(result, ref, key):
    values = {
        name: compare(doc, old(ref, "desktop-" + key, name))
        for name, doc in (
            ("source", result.source),
            ("question", result.question),
            ("answer", result.reply),
            ("citation", result.citation),
        )
    }
    doc = s.c.read(s.browser(ref))
    expected = doc.get("assets", doc.get("payload"))
    trace = "desktop-" + key + ".json"
    if trace in expected:
        import json

        saved = json.loads(s.prior(ref, trace))
        # The cursor returns a list of tuples. Compare both reports on the
        # public JSON wire, which represents each half-open pair as an array.
        writing = json.loads(json.dumps(result.report["writing"], allow_nan=False))
        for field in ("status", "bounds", "writing"):
            if field == "writing":
                for sub in ("stop", "intervals", "glyphs", "matches"):
                    assert saved[field][sub] == writing[sub], (key, sub)
                assert [v["action"] for v in saved[field]["steps"]] == [
                    v["action"] for v in result.report[field]["steps"]
                ]
            else:
                assert saved[field] == result.report[field]
    return values


def ordinary(unit):
    out = {}
    for i, (x, y) in enumerate(NOTICE):
        name = "notice" + str(i)
        ans = unit.submit(x, "answer", y)
        out[name] = check(ans, s.QUOTE, name)
        assert ans.report["typing"]["question"]["normalized"] == (i == 1)
        if i == 0:
            p, q = [v.proposed.description["ids"] for v in (ans.source, ans.question)]
            for k, left, right in (
                ("ids", p, q),
                ("single", ans.source.proposed.payload, ans.question.proposed.payload),
                ("paired", ans.source.eqr, ans.question.eqr),
                ("mixed", x, ans.question.eqr),
            ):
                obj = unit.submit(left, "answer", right)
                out[k] = check(obj, s.QUOTE, name)
    name = "desktop-missing"
    p, q = [old(s.QUOTE, name, v) for v in ("source", "question")]
    refusal = unit.submit(p, "answer", q)
    out["missing"] = check(refusal, s.QUOTE, "missing")
    assert refusal.report["status"] == "declined"
    src = s.prior(s.WRITE, "desktop-source.eqr")
    target = s.prior(s.WRITE, "desktop-translation.eqr")
    tr = unit.submit(src, "translate")
    out["translation"] = dict(
        source=compare(tr.source, src),
        answer=compare(tr.reply, target),
        parts=tr.report["translation"]["parts"],
    )
    assert tr.report["translation"]["complete"]
    reopened = unit.submit(tr.reply.eqr, "read")
    assert PairedStrip.loads(reopened.source.eqr) == PairedStrip.loads(target)
    out["return"] = check(
        unit.submit(NOTICE[0][0], "answer", NOTICE[0][1]), s.QUOTE, "notice0"
    )
    assert out["return"] == out["notice0"]
    for lang in ("vi", "de", "es"):
        for i in range(2):
            stem = lang + "-" + str(i)
            p, q = (
                s.photo(s.prior(s.LETTERS, k + ".png")) for k in (stem, lang + "-query")
            )
            out[stem] = check(
                unit.submit(p, "answer", q, layout="letters"), s.LETTERS, stem
            )
    return out


def signs(unit):
    raw = s.drawings()
    pairs = {}
    for ix, q in enumerate(ASK):
        sets = []
        for j, source in enumerate((raw, raw[::-1])):
            page = strip.with_drawings(MESSAGE, [v.original() for v in source])
            ans = unit.submit(page, "answer", q, temporary=True)
            trace = ans.report
            assert trace["register"]["size"] == 2
            got = PairedStrip.loads(ans.reply.eqr).reading.cells if ans.reply else ()
            refs = [source.index(k) for k in got if k in source]
            assert len(refs) == trace["register"]["returned"]
            sets.append(
                dict(
                    order=j,
                    exact=got == (source[ix],),
                    includes=ix in refs,
                    returned=refs,
                    action=[v["action"] for v in trace["writing"]["steps"]],
                    intervals=trace["writing"]["intervals"],
                    stop=trace["writing"]["stop"],
                    page=s.c.digest(page),
                    ink=trace["reply_sha256"],
                    crop=trace["citation_sha256"],
                    glyphs=len(got),
                )
            )
        one, two = sets
        assert all(
            one[k] == two[k]
            for k in (
                "action",
                "intervals",
                "returned",
                "stop",
                "glyphs",
                "exact",
                "includes",
            )
        )
        if one["returned"]:
            assert one["ink"] != two["ink"] and one["crop"] != two["crop"]
        pairs[("north", "south")[ix]] = sets
    return pairs


FORMS = ("𓁺", "𒀸")
SAMPLE = "樊 𰻞 龘 𓁺 𒀸 🔥"


def keyboard(unit, signs, output):
    """Send two unregistered type outlines in place of the historical crops."""
    from radial.ilm.tokens import vocabulary
    from radial.stream_folio import png
    from equisymbol.studio_ink import typeset

    controls = {}
    for v in [
        "北站的接驳车几点出发？",
        "行\n項 A    B。① ② ⑦ ㍿ Æ ß ﬁ Å",
        "München, Hà Nội, Fuß, árabe, ₺, Ω.",
        SAMPLE,
        "原貌：臺灣圖書館Ａ座。",
        "𓁺 𓐍 𒀸 𒎙 𓁺\nA    ộ",
    ]:
        doc = unit.submit(v, "read")
        raw = doc.source.eqr
        info = doc.report["typing"]["page"]
        assert not info["normalized"] and info["entered"] == info["cells"] == len(v)
        for val in (vocabulary().encode(v), raw, doc.reply.proposed.payload):
            alt = unit.submit(val, "read")
            assert raw == alt.reply.eqr and doc.reply.text == alt.reply.text
        if v == SAMPLE:
            output["typed.png"] = png(doc.reply.proposed.picture)
            output["typed.eqr"] = raw
        controls[s.c.digest(raw)] = info
    assert len(controls) == 6
    tests = []
    for ix, label in enumerate(("north", "south")):
        for order, glyphs in enumerate((FORMS, FORMS[::-1])):
            message = MESSAGE.replace("{1}", glyphs[0]).replace("{2}", glyphs[1])
            original = signs[label][order]
            result = unit.submit(message, "answer", ASK[ix], temporary=True)
            assert result.report["typing"]["page"]["outlined"] == 2
            assert result.report["register"]["size"] == 2
            assert [v["action"] for v in result.report["writing"]["steps"]] == original[
                "action"
            ]
            assert result.report["writing"]["intervals"] == original["intervals"]
            assert result.report["register"]["returned"] == len(original["returned"])
            layer = (
                PairedStrip.loads(result.reply.eqr).reading.cells
                if result.reply
                else ()
            )
            marks = [typeset.physical(x) for x in glyphs]
            assert (
                all(marks)
                and marks[0] != marks[1]
                and [marks.index(x) for x in layer if x in marks]
                == original["returned"]
            )
            assert (layer == (marks[ix],)) == original["exact"]
            if result.reply:
                for k, d in (
                    ("source", result.source),
                    ("answer", result.reply),
                    ("citation", result.citation),
                ):
                    dest = f"type-{label}-{order}-{k}"
                    output[dest + ".eqr"] = d.eqr
                    output[dest + ".png"] = png(d.original.picture)
            tests.append(
                dict(
                    direction=label,
                    order=order,
                    exact=original["exact"],
                    page=result.report["input_sha256"],
                    reply=result.report["reply_sha256"],
                    source=result.report["citation_sha256"],
                    same_choices=True,
                )
            )
    return dict(examples=controls, tests=tests)
