from itertools import islice
import numpy as np
from research.stream_interleaved_panel import Gallery, drawings, physical
from research.stream_mixed_material import language, lexicon


def test_controlled_new_key():
    c, j = language()
    g = Gallery(j)
    y = np.repeat(np.arange(45), 4)
    x = np.random.default_rng(3).integers(0, 256, (len(y), 28, 28), np.uint8)
    iterator = drawings(x, y, g)
    saw = set()
    w = lexicon(c)
    for _ in range(12):
        cases = list(islice(iterator, 4))
        msg = [k.message for k in cases]
        assert len({k.group for k in cases}) == 1
        saw.add(cases[0].language)
        assert msg[0].answer == msg[2].answer == msg[3].answer != msg[1].answer
        assert msg[0].user == msg[3].user != msg[1].user != msg[2].user
        assert msg[0].page == msg[2].page == msg[1].page != msg[3].page
        req, gold = zip(*(physical(j, g, t, w, i) for i, t in enumerate(cases)))
        assert req[0]["handles"] == req[1]["handles"] == req[3]["handles"]
        assert req[0]["visual"] == req[1]["visual"] == req[3]["visual"]
        assert req[0]["bank"] != req[1]["bank"] != req[3]["bank"]
        assert gold[0]["expected"] == gold[2]["expected"] == gold[3]["expected"] != gold[1]["expected"]
        assert [len(k["objects"]) for k in req] == [17, 17, 16, 17]
        assert all(len(k["objects"]) == 1 for k in gold)
        assert all(len(v.evidence["recordings"]) == 18 for v in cases)
    assert saw == {"en", "zh"}
