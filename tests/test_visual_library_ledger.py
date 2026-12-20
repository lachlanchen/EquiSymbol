from zipfile import ZipFile
from io import BytesIO
import pytest

from equisymbol.visual_dialogue import library
from research.visual_library import ledger as log, capture
from test_visual_library_feedback import table


def test_opaque_reply_round_trip():
    tab = table()
    p = library.Pen(tab)
    for row in [[0.2, 0.5, 0.1], [0.0, 0.0, 1.0], [0.3, 0.3, 0.3]]:
        p.write(row)
    reply = p.finish()
    buf = BytesIO()
    names = set()
    with ZipFile(buf, "w") as z:
        rec = log.archive(z, names, reply)
        assert log.archive(z, names, reply) == rec
        assert len(z.namelist()) == 1
    assert len(names) == 1
    with ZipFile(buf) as z:
        got = log.replay(z, set(), rec, tab)
        assert got.packet.payload == reply.packet.payload and got.actions == (1, 2, 0)
        with pytest.raises(ValueError):
            log.replay(z, set(), rec, tab.rotated())
        with pytest.raises(ValueError):
            log.replay(z, set(), {**rec, "actions": [1, 1, 0]}, tab)


def test_no_substitute_for_a_missing_page():
    assert capture.page_jobs(None, None, None, [1, 2], [None, None], False) == [
        None,
        None,
    ]
    tab = table()
    t = log.summary(tab)
    assert t["slots"] == log.summary(tab, True)["slots"]
    assert t["slots"][::-1] == log.summary(tab.rotated())["slots"]
    assert t["rgb"] != log.summary(tab, True)["rgb"]
