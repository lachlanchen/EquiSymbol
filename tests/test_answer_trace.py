"""Bytes, anonymous marks, address and stop semantics of public writer traces."""

from copy import deepcopy
from types import SimpleNamespace as View

import pytest
from equisymbol import answer_trace as a
from equisymbol.story_writer import Reply
from radial.stream_folio import Glyph, Folio
from research.writing_application import study as s


def strips(*n):
    return Folio(tuple(Glyph(1, 1, bytes((i, 17, 8, 255))) for i in n))


def pair():
    files = {}
    docs = dict(
        page=a.exposed(files, "page", None, strips(20, 30), strips(60, 90)),
        question=a.exposed(files, "question", None, strips(45), strips(60)),
    )
    root = a.quote(
        files,
        View(
            visible=strips(90),
            source=strips(30),
            word=None,
            left=1,
            right=2,
            probability=0.5,
        ),
    )
    literal = (3, 0, -1, 0.4, 0.4, 0.4, 0.1, 1)
    point = (1, 1, 0, 0.4, 0.2, 0, 0.1, 1)
    step = (2, 2, 3, 0.5, 0.4, 0, 0.1, 1)
    end = (0, 0, -1, 0.7, 0.7, 0.7, 0.1, 1)
    blank = Reply(None, None, "eos", (end,), ())
    marked = Reply(
        strips(60, 90, 61), strips(45, 30, 61), "eos", (point, step, literal, end), (1,)
    )
    outputs = {"root": root}
    for k in a.NAMES[1:]:
        outputs[k] = a.written(files, k, marked if k == "continue" else blank, 1, 2)
    return dict(schema=1, assets=a.PINS, documents=docs, answers=outputs), files


def test_verify_evidence_despite_repeated_shapes(tmp_path):
    record, files = pair()
    summary = s.audit(record, files.__getitem__)
    assert summary["continue"] == dict(page=1, question=1, drawn=1)
    assert record["answers"]["continue"]["trace"][1]["crossing"]
    assert record["answers"]["restart"]["proposed"] is None
    assert record["answers"]["root"]["proposed"]["unidentified"] == 1
    flight = a.Trial(record, files)
    flight.save(tmp_path / "one")
    with pytest.raises(FileExistsError):
        flight.save(tmp_path / "one")
    alternate = deepcopy(record)
    alternate["answers"]["continue"]["trace"][0]["field"] = "page"
    assert s.paths(alternate) != s.paths(record)
    with pytest.raises(AssertionError):
        s.audit(alternate, files.__getitem__)
    files["root-evidence.png"] = files["root.png"]
    with pytest.raises(AssertionError):
        s.audit(record, files.__getitem__)


@pytest.mark.parametrize(
    "operation,site", [(1, -1), (1, 1), (2, 0), (2, 2), (1, 4), (3, 1), (0, 2)]
)
def test_bad_witness(operation, site):
    with pytest.raises(ValueError):
        a.address(operation, site, 1, 2)


def test_no_stop_masquerading_as_answer():
    with pytest.raises(ValueError):
        a.written(
            {},
            "restart",
            Reply(None, None, "eos", ((1, 0, -1, 0.9, 0.9, 0.9, 0.1, 1),), ()),
            1,
            2,
        )


def test_headless_roster_still_pinned():
    rows = list(s.roster())
    assert len(rows) == 12 and rows[0][0] == "screen-energy"


def test_offline_view_and_unencoded_download(tmp_path):
    from equisymbol import trace_view
    from research.writing_application import browser

    record, files = pair()
    attack = "</script><script>throw Error('not content')</script>"
    items = [
        trace_view.one(record, files, question=attack, source=attack, reference=attack)
    ]
    path = tmp_path / "index.html"
    path.write_bytes(trace_view.build(items))
    assert attack.encode() not in path.read_bytes()
    with browser.sync_playwright() as pw:
        engine = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            result = browser.inspect(
                engine,
                path,
                dict(width=390, height=800),
                items,
                tmp_path / "mobile.png",
            )
            assert result["methods"] == 4 and result["positions"] == 4
        finally:
            engine.close()
