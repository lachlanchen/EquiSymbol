import pytest
from research.open_inscription.scored import unpack


@pytest.mark.parametrize("p,ok", [(0.49, False), (0.50, True), (1, True)])
def test_visibility(p, ok):
    pos = dict(x=1, y=2, visible=p, weight=0.01)
    raw = {"focus": {"expanded": {"point": pos, "crop": "abc" if ok else None}}}
    recovered = unpack(raw)
    assert recovered["focus"]["expanded"]["point"]["accepted"] is ok
    assert "accepted" not in pos
    raw["focus"]["expanded"]["crop"] = None if ok else "abc"
    with pytest.raises(ValueError):
        unpack(raw)
