"""No trained network or private data is needed for the packet checks."""

from pathlib import Path
from zipfile import ZipFile
import pytest

from radial.stream_exchange import loads
from radial.stream_folio import Folio
from radial.stream_page_language import Mark, read_ink
from radial.stream_partner import STOPS
from radial.stream_selection_base import lexicon
from research import emit_stream_page_language as run

data = run.data


def test_no_wrong_source_coalescence():
    f = data.key
    k = f("read", "a", None)
    assert (
        len(
            {
                k,
                f("translate", "a", None),
                f("read", "a\n", None),
                f("read", "a", "8" * 64),
                f("read", "a", "9" * 64),
            }
        )
        == 5
    )
    for task, p, image in [
        ("read", " ", "8" * 64),
        ("read", "abc", "444"),
        ("translate", "a", "1" * 64),
        ("read", "a\0b", None),
    ]:
        with pytest.raises(ValueError):
            f(task, p, image)


def test_archives_partial_unicode_without_replacing_it(tmp_path: Path):
    # Raw optical steps split 中 into unnameable byte drawings here.
    _, j = lexicon()
    spelling = j.alphabet.spelling

    class Render:
        index = type("Index", (), dict(joint=j, stops=STOPS))

        def render(self, seq):
            return spelling.render(b"".join(spelling.bytes(m.surface) for m in seq))

    a = "中".encode()
    v = tmp_path / "w.zip"
    m1 = Mark(spelling.render(a[:2]), "word")
    m2 = Mark(spelling.render(a[2:]), "word")
    eos = Mark(Folio(()), "close")
    with ZipFile(v, "w") as z:
        store = run.Archive(z, j)

        def make(seq, feedback):
            r = read_ink(Render(), seq, feedback)
            return run.actual(store, r, [run.summary(m) for m in seq])

        early = make([m1], [32])
        complete = make([m1, m2, eos], [32, 56, STOPS[0]])
        empty = make([eos], [STOPS[0]])
    assert not early["valid_utf8"] and early["stop"] == "cap" and early["wire"] == early["physical"]
    assert complete["text"] == "中" and complete["valid_utf8"] and complete["stop"] == "eos"
    assert complete["physical"] != complete["wire"]
    assert empty["text"] == ""
    with ZipFile(v) as z:
        for r in (early, complete, empty):
            for rail in ("wire", "physical"):
                raw = z.read(r[rail])
                assert data.digest(raw) == r[rail]
                im = j.read(loads(raw, j)).cells
                assert spelling.bytes(im) == (a[:2] if r is early else a if r is complete else b"")
