from types import SimpleNamespace

import pytest
import numpy as np
from equisymbol.paired_stream import PairedStrip
from equisymbol.reading_order.bridge import Bridge, Record, digest, paper_trace
from radial.stream_folio import Folio
from radial.ilm.tokens import lexicon
from research.reading_order import grade, audit, reserve


def packet(text):
    line = Folio(tuple(lexicon().alphabet.spelling.cell(ch) for ch in text))
    return PairedStrip(line, line).eqr


def translated():
    crop = packet("salt and sun")
    rendered = packet("海盐日出")
    detail = dict(
        input_sha256=digest(crop),
        output_sha256=digest(rendered),
        glyphs=4,
        source_cells=list(range(12)),
        source_marks=12,
        parts=[
            dict(source_marks=[0, 4], target_marks=[0, 2]),
            dict(source_marks=[5, 12], target_marks=[2, 4]),
        ],
    )
    return crop, Record("write", rendered, "海盐日出", True, 0, detail)


def test_project():
    crop, written = translated()
    both = paper_trace(crop, written, 1, 3)
    assert [v["source"] for v in both] == [[0, 4], [5, 12]]
    assert [v["question_hit"] for v in both] == [[1, 2], [2, 3]]
    assert [v["section"] for v in paper_trace(crop, written, 2, 4)] == [1]
    assert (
        paper_trace(crop, written, 0, 2)[0]["ink"]
        == PairedStrip.loads(crop).select(0, 4).original.fingerprint
    )


def test_reject():
    crop, written = translated()
    with pytest.raises(ValueError):
        paper_trace(packet("salt"), written, 0, 3)
    with pytest.raises(ValueError):
        paper_trace(crop, written, 1, 5)
    written.detail["parts"][0]["target_marks"][1] = 1
    with pytest.raises(ValueError):
        paper_trace(crop, written, 1, 3)


def test_physical_intermediate_without_side_channel():
    crop, w = translated()
    x = Record("read", crop, "unused text", True, 0, {})
    calls = []

    def write(v):
        calls.append(v)
        return SimpleNamespace(
            packet=w.packet, text=w.text, trace={**w.detail, "complete": True}
        )

    def quote(v, r):
        calls.append((v, r))
        return SimpleNamespace(
            eqr=packet("盐日"), text="盐日", record={"bounds": [1, 3]}
        )

    runner = Bridge(SimpleNamespace(read=quote), SimpleNamespace(respond=write))
    view = runner.write(x)
    result = runner.through_page(x, view, x)
    assert result.text == "盐日" and len(result.detail["contexts"]) == 2
    assert calls == [crop, (w.packet, crop)]
    runner.reader.read = lambda *x: SimpleNamespace(
        eqr=packet("盐"), text="盐", record={"bounds": [1, 3]}
    )
    with pytest.raises(RuntimeError):
        runner.answer(x, x)


def test_no_credit_for_partial_or_missing():
    assert (
        grade.measure({"complete": False, "packet": "y", "text": "海盐"}, ["海盐"])[
            "exact"
        ]
        == 0
    )
    x = Record("read", None, "", False, 0, {})
    b = Bridge(None, None)
    assert not b.write(x).packet and not b.answer(x, x).complete and b.reopen(x) is None
    for name, ref in (
        ("海，盐", ["海盐"]),
        ("盐盐", ["海盐"]),
        ("x", ["X"]),
        ("", [""]),
    ):
        result = grade.measure(dict(complete=bool(name), text=name, packet="a"), ref)
        assert (result["exact"], result["f1"]) == audit.credit(name, ref)


def test_select_independent_of_answers():
    def p(x):
        return dict(qas=[dict(id=z) for z in x])

    records = dict(paragraphs=[p(["a"]), p(["b", "c", "e"]), p(["f", "g"])])
    rows = list(reserve.selected({"en": [records], "zh": [records]}))
    assert len(rows) == 1 and rows[0][1] > 0 and len(set(rows[0][2])) == 2
    with pytest.raises(ValueError):
        list(
            reserve.selected({"en": [records], "zh": [dict(paragraphs=[p(["wrong"])])]})
        )


def test_exact_order_controls_and_recount():
    rows = []
    mats = []
    for n in range(8):
        refs = dict(
            group=n,
            zh=dict(questions=["一", "二"], answers=[["甲"], ["乙"]]),
            en=dict(answers=[["a"], ["b"]]),
        )
        output = dict(group=n, outcomes={})

        def emit(t):
            return dict(
                text=t,
                complete=True,
                packet="x",
                detail=dict(parts=[dict(stop="eos")], glyphs=len(t)),
                seconds=0.5,
            )

        out = output["outcomes"]
        out["writing"] = emit("甲乙")
        out["en"] = emit("abc")
        grid = {}
        for k in ("quote", "english", "page", "published"):
            matrix = np.zeros((2, 2, 2))
            for i, v in enumerate(("甲", "乙")):
                j = str(i)
                out["q_zh" + j] = emit("数字")
                out[k + "_selection" + j] = emit("ab"[i])
                ok = k != "quote" or n == i
                out[k + j] = emit(v if ok else "水")
                matrix[i, i] = [int(ok)] * 2
            grid[k] = matrix
        rows.append(grade.observation(refs, output))
        mats.append(grid)
    combined = grade.summarize(rows, True, True)
    assert combined["decision"]["eligible"] == dict(page=True, quote=False)
    assert combined["decision"]["advantage"] == "page"
    assert audit.verify_arrays(combined, mats)["intervals"] == 10
    assert not any(grade.summarize(rows, False, True)["decision"]["eligible"].values())
    combined["page_minus_quote"]["exact"]["ci"][0] = 0.1
    with pytest.raises(AssertionError):
        audit.verify_arrays(combined, mats)


def test_orders_bound_into_same_application():
    from equisymbol.reading_order import application
    import json

    for options in (["page"], ["quote"], ["page", "quote"]):
        code = application.ui(options)
        assert b"__ORDERS_ALLOWED__" not in code
        assert b"const allowed = " + json.dumps(options).encode() + b";" in code
    for options in ([], ["page", "page"], ["ask"]):
        with pytest.raises(ValueError):
            application.ui(options)
