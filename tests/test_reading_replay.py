"""Only this tiny test fixture forces the third decision to terminate."""

from types import SimpleNamespace as S

import numpy as np
import pytest
import torch
from transformers.cache_utils import DynamicCache

from equisymbol.document_eye import replay
from equisymbol.visual_dialogue import reading_notebook as book, surface
import test_ilm_memory as fixtures

desk, loaded, page = fixtures.desk, fixtures.loaded, fixtures.page


@pytest.fixture
def stopped(monkeypatch):
    step = surface.Surface.step

    def two_then_stop(self, value):
        if len(self.ids) == 2:
            value = np.zeros(surface.SIZE, dtype=np.float32)
            value[surface.STOPS[-1]] = 1
        return step(self, value)

    monkeypatch.setattr(surface.Surface, "step", two_then_stop)


@torch.inference_mode()
def test_both_questions_fresh_follow_and_restart(desk, page, stopped):
    reader = desk.app._gate.base
    eager = book.Notebook(reader)
    fast = replay.Notebook(reader)
    for q, params in [
        ("Q?", dict(page=page)),
        ("Why?", dict(follow=True)),
        ("Q?", dict(page=page)),
        ("Q?", {}),
        ("Why?", dict(follow=True)),
    ]:
        original = eager.ask(q, sight=True, limit=4, **params)
        fast.workspace.slots.fill_(float("nan"))
        now = fast.ask(q, sight=True, limit=4, **params)
        assert original.reply.answer.record() == now.reply.answer.record()
        assert original.reply.turn.result.reused == now.reply.turn.result.reused
        assert original.reply.about == now.reply.about
        assert eager.storage() == fast.storage()
        assert now.reply.answer.complete
        fast.workspace.slots.fill_(float("nan"))
        assert book.same_bits(eager.history, fast.history)


@torch.inference_mode()
def test_roll_back_and_release(desk, page, stopped):
    fast = replay.Notebook(desk.app._gate.base)
    with pytest.raises(ValueError):
        fast.ask("?", follow=True, sight=True)
    with pytest.raises(ValueError):
        fast.ask("?", page=page)
    fast.ask("A", page=page, sight=True, limit=4)
    first = fast.history

    def cancel(i, mark):
        if i == 1:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        fast.ask("B", follow=True, sight=True, limit=4, before_feedback=cancel)
    assert first is fast.history
    assert not fast.workspace.n and not fast.workspace._lock.locked()
    with pytest.raises(OSError), fast.tentative():
        fast.ask("B", follow=True, sight=True, limit=4)
        assert fast.history is not first
        raise OSError("failed export")
    assert first is fast.history
    fast.ask("C", follow=True, sight=True, limit=1)
    assert fast.history is None and fast.storage()["page"] > 0


@torch.inference_mode()
def test_three_axis_crossover(desk):
    net = desk.app._gate.base.net
    w = replay.Notebook(desk.app._gate.base).workspace
    gen = torch.Generator().manual_seed(708)
    history = [
        tuple(
            torch.randn((1, w.shape[0], 126, w.shape[1]), generator=gen, dtype=w.dtype)
            for _ in range(2)
        )
        for _ in range(w.depth)
    ]
    ref = DynamicCache.from_legacy_cache(tuple(history))
    fast = DynamicCache.from_legacy_cache(tuple(history))
    w.slots.fill_(float("nan"))
    pos = torch.tensor([125, 45, 71, 112], dtype=torch.long).view(4, 1, 1)
    w._begin(fast, pos[1:])
    for j, code in enumerate((56, 43, 148, 110, 27)):
        pos.add_(1)
        out = net.model(
            input_ids=torch.tensor([[code]]),
            position_ids=pos,
            attention_mask=torch.ones(1, 127 + j, dtype=torch.long),
            past_key_values=ref,
            use_cache=True,
        )
        actual = w._append(code)
        assert torch.equal(
            actual.scores, net.lm_head(out.last_hidden_state[:, -1]).float()
        )
        ref = out.past_key_values
    w._export(fast)
    w.slots.zero_()
    assert w.n == 131 and book.same_bits(S(keys=ref, n=131), S(keys=fast, n=131))
