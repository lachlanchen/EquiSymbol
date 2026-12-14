from research.assess_stream_extent import paired, pair_gate, prediction
from radial.stream_folio import Glyph, Folio
import numpy as np


def test_uniform_answers():
    p = Folio((Glyph(1, 1, b"\0" * 4),) * 3)
    table = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, -np.inf]])
    y = prediction(table, ((0, 1), (1, 2)), p)
    assert y["ties"] == 5 and y["gold"] == 0.4 and y["exact"]
    table[0, 1] = 2.0
    y = prediction(table, ((0, 1), (1, 2)), p)
    assert y["ties"] == 1 and y["contains"] and not y["exact"]


def test_pairs_preserve_articles():
    def trial(doc, z):
        return dict(
            answers={k: dict(exact=bool(v), left=0, right=1 + v) for k, v in [("a", z), ("b", 1 - z)]},
            doc=doc,
            index=0,
        )

    rows = [trial(doc, j) for doc in range(12) for j in (0, 1)]
    assert paired(rows, "a", "b")["interval"] == [0.0, 0.0]
    vals = {
        "comparisons": {
            "nested-raw": {"interval": [0.0, 1.0]},
            "nested-length": {"interval": [0.0, 1.0]},
        }
    }
    assert pair_gate({"zh": vals, "en": vals})["checks"] == {
        "zh-raw": False,
        "zh-length": True,
        "en-raw": True,
        "en-length": True,
    }
