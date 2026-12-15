from copy import deepcopy
import json

import pytest

from radial.ilm.second_ink import _archive, draft
from radial.stream_written_page import Page, Answer, reenter, read_bytes
from radial.stream_visible_reply import DRAW, LIFT, HALT, AREA
from radial.stream_visible_steps import Event, Emission
from radial.stream_folio import Folio, Glyph
from equisymbol.consult import parser, run


def case():
    page = Page((Glyph(1, 1, bytes([31, 29, 38, 255])),))
    draw = Event(DRAW, -0.12, bytes([7]) * AREA, None, None, None, 0, None, 0)
    lift = Event(LIFT, -0.17, None, 0, 0, 0.0, 1, None, 1)
    stop = Event(HALT, -0.02, None, None, None, None, 0, None, 0)
    base = Answer.render(page, Emission((lift, draw, draw, stop), "eos"))
    given = Answer.render(page, Emission((lift, lift, draw, stop), "eos"))
    return given, base, json.loads(json.dumps(_archive(base, given)))


def test_preserve_both_draft_and_visible_history():
    result, original, record = case()
    assert result.cells != original.cells
    assert record["boundaries"]["events"] == [1, "stamp", "stamp"]
    before = draft(result.cells, record)
    assert before == original.cells
    assert read_bytes(before.cells[1]) == bytes([7]) * AREA
    assert reenter(before, record["boundaries"]) == original.parts


@pytest.mark.parametrize("field", ["position", "step", "stamp"])
def test_damaged_change_refused(field):
    v, _, r = case()
    changed = deepcopy(r)
    changed["previous"][0][field] = 0 if field != "stamp" else bytes(AREA).hex()
    with pytest.raises(ValueError):
        draft(v.cells, changed)
    with pytest.raises(ValueError):
        draft(Folio(v.cells.cells[1:]), r)


def test_no_unpinned_cli_head(tmp_path):
    options = parser().parse_args(
        [
            "--question",
            "月",
            "--writer",
            str(tmp_path),
            "--collection",
            "unread.json",
            "--emission",
            "bogus",
            "--output",
            str(tmp_path / "absent"),
        ]
    )
    with pytest.raises(ValueError, match="sha256"):
        run(options)
    assert not options.output.exists()
