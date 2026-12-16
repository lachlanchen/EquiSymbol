"""Distinguish predictions, allowed names, ambiguity and visual abstention."""

import json
import struct
import pytest

from equisymbol import spell
from equisymbol.lessons import print_answer, concatenate, quote_answer
from equisymbol.continuation import History


def test_correction_table():
    a, b = bytes(256), bytes([1]) * 256
    aliases = b"[[1,[65,66]]]"
    patch = struct.pack("<HII", 1, 67, 66)
    labels = struct.pack("<ii", 90, -1)
    x = spell._unpack(a + b, labels, aliases, patch)
    row = spell.Strip(tuple(x.values()))
    assert row.text() == "ZB" and row.text("unique") == "Z\ufffc" and row.text("learned") == "ZC"
    assert row.report("compatible")["cells"][1]["matches"] is False
    for raw in (b"", patch * 2, struct.pack("<HII", 1, 67, 67), struct.pack("<HII", 1, 55296, 66)):
        with pytest.raises(ValueError):
            spell._unpack(a + b, labels, aliases, raw)
    with pytest.raises(ValueError):
        row.text("other")


def test_visible_history(tmp_path, capsys):
    reader = spell.speller()
    assert reader.stamp(b"\x13" * 256) == spell.UNKNOWN
    with pytest.raises(ValueError):
        reader.stamp(b"")
    w = print_answer("日")
    h = concatenate("河流", quote_answer(w.visual, 0, 1))
    first = reader.read(h, copies=False)
    assert first.text() == "河流\ufffc"
    assert first.cells[-1].origin == "copy"
    for name, data in h.files().items():
        (tmp_path / name).write_bytes(data)
    assert History.load(tmp_path) == h
    spell.main([str(tmp_path), "--no-copies"])
    report = json.loads(capsys.readouterr().out)
    assert report["text"] == first.text()
    assert report["cells"][-1]["name"] is None
