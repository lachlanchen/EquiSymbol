import numpy as np
import pytest
from research.visual_lessons import assess as ac, recount as rc


def test_chart_arithmetic():
    candidates = [
        "",
        None,
        "42",
        "5.1",
        "42.0",
        "word",
        "1e-5",
        "3_0",
        "9.70%",
        "-.10",
        "100000",
        " 1 ",
        "-10.2%",
        "1e55",
        ".5",
        "-1e600",
        "9.9 %",
    ]
    for pred in candidates:
        for ans in candidates[2:]:
            assert (
                rc.chart(pred, [ans])
                == ac.chart([ans], dict(text=pred, stop="stop"))["primary"]
            )


def test_frequency_recount(monkeypatch):
    monkeypatch.setattr(ac, "DRAWS", 731)
    rng = np.random.default_rng(898)
    panel = [
        dict(
            task="scene",
            family=str(v),
            values={
                k: dict(
                    primary=float(rng.choice([0.3, 1.0, 0.0, 0.6, 0.9])),
                    mmf=1.0,
                    usable=True,
                    feedback=1,
                    time=0.003,
                    stop="stop",
                    packet="a",
                )
                for k in ("ink.typed", "original.printed", "continued.printed")
            },
        )
        for v in rng.integers(11, size=29)
    ]
    tables = ac.summarize(panel)
    assert rc.resample(panel, tables, 731)["intervals"] == 9
    tables["scores"]["ink.typed"]["lower"] += 1e-5
    with pytest.raises(AssertionError):
        rc.resample(panel, tables, 731)
