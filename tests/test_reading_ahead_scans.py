from io import BytesIO
from PIL import Image
import pytest
from research.reading_ahead import scan_score as score, scan_output, scans
from equisymbol.visual_dialogue import ink, layout
from research.visual_dialogue import common


def test_measured_answer():
    def check(t, stop):
        return score.rate(dict(text=t, valid=stop != "cap", stop=stop), ["John Smith"])

    assert check("John Smith", "close")["literal"] == 1
    assert check("John Smith", "cap")["anls"] == 0
    assert check("john   SMITH", "stop")["exact"] == 1
    assert 0.5 < check("John Smit", "stop")["anls"] < 1
    with pytest.raises(ValueError):
        score.rate(dict(text="John Smith", valid=True, stop="cap"), ["John Smith"])


def test_shift_and_ties():
    cases = []
    for i in range(3):
        data = {}
        for arm in scan_output.ARMS:
            data[arm] = {}
            for v in common.VIEWS:
                hit = arm == "forecast" and v != "replacement"
                data[arm][v] = dict(
                    exact=hit, literal=hit, anls=float(hit), stopped=True, stop="close"
                )
        cases.append(dict(scores=data))
    stats = score.comparison(cases)
    assert stats["paired"]["forecast-small/photograph"]["anls"]["lower"] == 1.0
    assert stats["paired"]["forecast/photograph-replacement"]["exact"]["wins"] == 3
    assert stats["paired"]["forecast/photograph-typed"]["anls"]["ties"] == 3


def test_automatic_document_input():
    im = ink.snapshot("Where is the bill?\nFind this number 456.")
    data = BytesIO()
    im.save(data, format="PNG")
    from pathlib import Path

    if not Path(layout.WEIGHT).is_file():
        pytest.skip("local word detector unavailable")
    frame, n = scans.prepare_page(data.getvalue(), layout.detector())
    assert isinstance(frame, Image.Image) and n >= 0
    assert im.tobytes() == frame.tobytes()
