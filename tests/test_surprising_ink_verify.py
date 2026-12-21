import pytest
from research.surprising_ink import verify as v, emit
from equisymbol.visual_dialogue import gap_decision as g
from radial.stream_folio import png


def test_record_pixel_guard():
    cells = g.print_cells("上水", 0)
    assert v.decode(png(cells.cells[0].original())) == cells.cells[0]

    def unchanged():
        return {
            "offer": None,
            "forced": emit.impression(cells),
            "output": emit.impression(cells),
        }

    source = {"id": "x", "source": "上水"}
    table = {cell.digest: cell for cell in cells.cells}
    idx = {(0, k): i + 1 for i, k in enumerate(table)}
    ledger = {
        "id": "x",
        "length": 2,
        "source": emit.impression(cells),
        "face": 0,
        "ink": list(table),
        "addresses": [1, 2],
        "arms": {m: unchanged() for m in g.ARMS},
    }
    assert v.check_line(ledger, source, 0, table, idx)["actions_checked"] == 8
    offer = dict(site=1, ink=ledger["ink"][0], address=1, log_odds=0.25, accepts=True)
    ledger["arms"]["markov"]["offer"] = offer
    with pytest.raises(ValueError):
        v.check_line(ledger, source, 0, table, idx)
    new = emit.impression(g.print_cells("上上", 0))
    ledger["arms"]["markov"].update(forced=new, output=new)
    assert v.check_line(ledger, source, 0, table, idx)["markov_actions"] == 1
    ledger["arms"]["markov"]["offer"]["log_odds"] = -0.5
    with pytest.raises(ValueError):
        v.check_line(ledger, source, 0, table, idx)
