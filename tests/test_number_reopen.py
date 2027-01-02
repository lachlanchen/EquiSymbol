"""Verify the same pixel, cache and stop boundaries used in the measurement."""

from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile
import orjson
import torch
import pytest
from equisymbol.answer_runs.tape import Tape
from equisymbol.ink_translation.addresses import Surface, pixels
from equisymbol.phrase_ink.alphabet import Alphabet
from equisymbol.written_numbers.forms import Writer, Problem
from radial.stream_folio import Glyph
from research.written_numbers import emit, reopen


def fixtures():
    tape = Tape.__new__(Tape)
    alphabet = Alphabet.__new__(Alphabet)
    alphabet.paths = ((), (2,), (3,), (2, 3))
    alphabet.count = len(alphabet.paths)
    alphabet.indices = {v: i for i, v in enumerate(alphabet.paths)}
    ink = Surface.__new__(Surface)
    ink.names = ["", "", "5", "y"]
    ink.picture = [
        None,
        None,
        Glyph(1, 1, b"\x11\x12\x13\xff"),
        Glyph(1, 1, b"\x77\x88\x99\xff"),
    ]
    ink.inverse = {pixels(g): i for i, g in enumerate(ink.picture) if i > 1}
    tape.ink, tape.abc = ink, alphabet
    return tape


class TestBody:
    output = torch.zeros(1)
    shape = SimpleNamespace(max_steps=1536)

    def hidden(self, x, **opts):
        # Use every mark as feedback. Proposed run 3 contains a letter.
        k = 3 if opts.get("cache") is None else 0
        if not k:
            assert x.eq(3).all()
        logits = torch.zeros((*x.shape, 4))
        logits[:, :, k] = 3.0
        return logits, True

    def head(self, x):
        return x


def test_written_runs_and_reopening():
    t = fixtures()
    w = Writer(t, TestBody())
    requests = [Problem((2,), (), (1, 2, 3)), Problem((3,), (), (2,))]
    raw = w.write(requests)
    assert raw[0]["text"] == raw[1]["text"] == "5y"
    f = BytesIO()
    with ZipFile(f, "w") as z:
        stored = emit.commit(z, set(), raw[0])
    j = orjson.loads(orjson.dumps(stored))
    with ZipFile(f) as z:

        def read(k):
            return z.read(k + ".eqr")

        reopen.recover(t, j, read)
        for key, bad in [
            ("actions", [3, 2]),
            ("widths", [1, 1]),
            ("stop", "limit"),
            ("text", "5"),
        ]:
            broken = deepcopy(j)
            broken[key] = bad
            with pytest.raises(AssertionError):
                reopen.recover(t, broken, read)
        broken = deepcopy(j)
        broken["trace"][0][0] = 1
        with pytest.raises(AssertionError):
            reopen.recover(t, broken, read)


def test_natural_empty_and_limit():
    t = fixtures()
    e = dict(
        trace=[[0, 0, 1.0, 1.0, 0]],
        stop="eos",
        text="",
        actions=[],
        widths=[],
        output=None,
    )
    reopen.recover(t, e, None)
    packet = t.ink.packet([2] * 128)
    long = dict(
        trace=[[1, 1, 1.0, 1.0, 1]] * 128,
        stop="limit",
        text="5" * 128,
        actions=[2] * 128,
        widths=[1] * 128,
        output="raw",
    )
    reopen.recover(t, long, lambda k: packet)
    with pytest.raises(AssertionError):
        reopen.recover(t, dict(long, stop="eos"), lambda k: packet)


def test_groups_cover_once():
    width = {i: 5 + i * 4 for i in range(220)}
    batches = list(emit.batches(width))
    assert sorted(sum(batches, [])) == list(width)
    assert all(
        0 < len(group) <= emit.BATCH
        and max(width[i] for i in group) * len(group) <= emit.LIMIT
        for group in batches
    )
    with pytest.raises(ValueError):
        list(emit.batches({1: 4097}))
