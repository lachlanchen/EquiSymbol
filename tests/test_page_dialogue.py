"""A miniature writer only in these tests. The production tests use the full writer."""

import pytest
import torch

import test_reading_replay as fixtures
from equisymbol.document_eye import page_dialogue as d
from equisymbol.visual_dialogue import reading_field, reading_notebook, prompt

desk, loaded, page, stopped = (
    fixtures.desk,
    fixtures.loaded,
    fixtures.page,
    fixtures.stopped,
)


def test_coverage_for_all_page_questions():
    for x, y in [(1, 1), (900, 91), (67, 451), (1200, 865), (6, 400)]:
        h, w = reading_field.grid((x, y), prompt.ASK)
        assert 5 * h * w >= 4 * prompt.ASK and h * w <= 384
        h, w = reading_field.grid((x, y), 2560)
        assert 2048 <= h * w <= 2560


@torch.inference_mode()
def test_four_answers_on_one_page(desk, page, stopped):
    reader = desk.app._gate.base
    new = d.Notebook(reader)
    old = reading_notebook.Notebook(reader)
    args = dict(sight=True, limit=4, page=page)
    now = new.ask("Where?", **args)
    first = old.ask("Where?", **args)
    assert first.reply.answer.record() == now.reply.answer.record()
    assert reading_notebook.same_bits(old.history, new.history)
    base = new.storage()["page"]
    ids = new.history.content.ids
    for j in range(1, 7):
        photo = page if j == 3 else "Who?"
        n = new.history.n
        out = new.ask(photo, follow=True, sight=True, limit=4)
        assert out.reply.turn.result.reused == n
        assert out.reply.answer.complete and new.history.n > n
        assert new.history.content.ids[:n] == ids
        ids = new.history.content.ids
        assert new.history.content.planes[-1].length <= 384
        assert (
            new.storage()["page"] == base and now.reply.turn.page == out.reply.turn.page
        )
        assert len(new.history.content.planes) == 2 + j
    new.forget()
    assert new.history is None and new.storage()["page"] == base
    assert (
        new.ask("Where?", **args).reply.answer.record() == first.reply.answer.record()
    )


def test_no_page_is_still_a_full_sheet(desk, page, stopped, monkeypatch):
    # The miniature fixture replaces plane() with a tiny tensor. Inspect
    # the budgets at its boundary independently of the fake tensor size.
    original = reading_field.plane
    actual = []

    def track(proc, image, budget):
        actual.append(budget)
        return original(proc, image, budget)

    monkeypatch.setattr(reading_field, "plane", track)
    new = d.Notebook(desk.app._gate.base)
    new.ask(page, sight=True, limit=4)
    new.ask(page, sight=True, follow=True, limit=4)
    assert actual == [2560, 2560]
    actual.clear()
    new.ask("Ask", page=page, sight=True, limit=4)
    new.ask(page, sight=True, follow=True, limit=4)
    assert actual == [2560, 384, 384]


@torch.inference_mode()
def test_interruption_does_not_advance(desk, page, stopped):
    new = d.Notebook(desk.app._gate.base)
    new.ask("First?", page=page, sight=True, limit=4)
    before = new.history

    def fail(i, cell):
        raise InterruptedError

    with pytest.raises(InterruptedError):
        new.ask("Now?", follow=True, sight=True, limit=4, before_feedback=fail)
    assert before is new.history
    with pytest.raises(ValueError):
        new.ask("No", follow=True, sight=True, limit=True)
    assert before is new.history
    with pytest.raises(RuntimeError):
        with new.tentative():
            new.ask("A?", follow=True, sight=True, limit=4)
            raise RuntimeError("export")
    assert before is new.history
    new.close()
    with pytest.raises(ValueError):
        new.ask("Now?", follow=True, sight=True, limit=4)
