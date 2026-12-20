from types import SimpleNamespace
import torch
import pytest

from equisymbol.visual_dialogue import library, columns, prompt, volume as v
from test_visual_library import sign
from test_visual_trace import tiny
from research.printed_questions.prepare import processor


def table():
    return v.Table("Test", (sign(2, "First"), sign(4, "Second")))


def test_empty_and_cap():
    p = library.Pen(table())
    assert p.write([3, 3, 2]) == 0
    reply = p.finish()
    assert not reply.packet.ink.cells and reply.stop == "stop"
    with pytest.raises(RuntimeError):
        p.write([3, 3, 2])
    p = library.Pen(table())
    p.write([-1.0, 3.0, 3.0])
    with pytest.raises(ValueError):
        p.finish()
    for _ in range(columns.MAX_ROWS - 1):
        p.write([-1.0, 3.0, 3.0])
    assert p.finish().actions == (1,) * 10
    assert p.finish().stop == "cap"


def test_fixed_spelling_required():
    class Registry:
        def __init__(self):
            self.calls = []

        def lookup(self, value):
            self.calls.append(value)

    shelf = Registry()
    assert (
        library.read_page(shelf, SimpleNamespace(complete=False, text="a"))[1]
        == "incomplete_title"
    )
    assert shelf.calls == []
    assert (
        library.read_page(shelf, SimpleNamespace(complete=True, text="X"))[1]
        == "title_absent"
    )
    assert shelf.calls == ["X"]


def test_cached_handoff():
    trunk = tiny()
    proc = processor()
    codes = columns.digits(proc.tokenizer)
    book = table()
    q = prompt.Plane.prepare(proc, v.strip("I"), prompt.ASK)
    page = library.photograph(proc, book)
    jobs = [(q, page, book), (page, q, book.rotated())]
    steps = []
    hook = trunk.register_forward_pre_hook(
        lambda m, a, kwargs: steps.append(kwargs["input_ids"].clone()), with_kwargs=True
    )
    rec = []
    travel = [(2, 0), (1, 2, 1, 0)]

    def rewrite(i, t, mark):
        x = travel[i][t]
        return jobs[i][2].rows[x - 1].ink if x else None

    try:
        vals = library.select(
            trunk,
            proc,
            jobs,
            before_feedback=lambda i, t, g: rec.append((i, t, g)),
            intervene=rewrite,
        )
    finally:
        hook.remove()
    assert len(rec) == 6 and [v.actions for v in vals] == travel
    assert steps[1].tolist() == [[codes[2]], [codes[1]]]
    assert steps[2].tolist() == [[codes[0]], [codes[2]]]
    assert steps[3].tolist() == [[prompt.PAD], [codes[1]]]
    for i, reply in enumerate(vals):
        assert (
            tuple(z[2] for z in rec if z[0] == i and z[2] is not None)
            == reply.packet.ink.cells
        )
        assert reply.packet.ink.cells[0] == book.rows[1].ink
        q0, p0, t0 = jobs[i]
        (single,) = library.select(
            trunk, proc, [(q0, p0, t0)], intervene=lambda j, t, g: rewrite(i, t, g)
        )
        torch.testing.assert_close(
            torch.tensor(reply.logits),
            torch.tensor(single.logits),
            atol=1e-5,
            rtol=1e-5,
        )
