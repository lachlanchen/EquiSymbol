"""Independent typed and altered-image histories under one shared writer."""

import pytest
import torch

from equisymbol.visual_dialogue import shared_writing as fast, surface
from equisymbol.visual_dialogue import (
    sightline_session as speech,
    reading_notebook as n,
)
from research.shared_writing import reference, attention

import test_ilm_memory as fixtures

desk, loaded, page = fixtures.desk, fixtures.loaded, fixtures.page


def test_buckets():
    assert fast.MAX == 6656
    assert len(set(fast.bucket(i) for i in range(1, fast.MAX + 1))) == 52
    for i in range(1, fast.MAX + 1):
        cap = fast.bucket(i)
        assert i <= cap < i + 128 and cap % 128 == 0 and cap <= fast.MAX
    for bad in (0, -1, 6657, True, 1.4):
        with pytest.raises(ValueError):
            fast.bucket(bad)
    rows = [
        dict(
            n=i,
            cap=fast.bucket(i),
            errors=0,
            values=4096,
            max_abs=0.0,
            unused_equal=True,
        )
        for i in attention.lengths()
    ]
    assert attention.certified(rows)
    assert not attention.certified(rows[:-1])
    rows[-1]["errors"] = 1
    assert not attention.certified(rows)


def paired(work, r, prompt, cap, history=(None, None), change=None):
    target = [
        speech.extend(r.proc.tokenizer, past, prompt) if past else prompt
        for past in history
    ]

    def run(call, t, past):
        scores = []
        marks = []
        answer, cache = call(
            r.net,
            t,
            past,
            cap,
            lambda i, s: marks.append((i, s.surface.fingerprint, s.boundary, s.ties)),
            inspect=lambda i, x: scores.append(x.view(torch.uint8)),
            intervene=change,
        )
        return answer, cache, torch.cat(scores), marks

    a, b = (
        run(reference.compose, target[0], history[0]),
        run(work.compose, target[1], history[1]),
    )
    assert a[0].record() == b[0].record() and a[3] == b[3]
    assert torch.equal(a[2], b[2])
    if a[1] is None:
        assert b[1] is None
    else:
        assert a[1].content.ids == b[1].content.ids and n.same_bits(a[1], b[1])
    assert work.n == 0 and not work._lock.locked()
    return b[0], (a[1], b[1])


@torch.inference_mode()
def test_separate_prefixes_and_untied_scores(desk, page):
    r = desk.app._gate.base
    work = fast.Workspace(r.net)
    assert (
        r.net.lm_head.weight.data_ptr()
        != r.net.model.language_model.embed_tokens.weight.data_ptr()
    )
    pic = speech.compile_request(r, r.compose("Why?"), page, "whole", sight=True).target
    typed = speech.compile_request(r, r.compose("Q" * 115), None, "whole").target
    for t in (typed, pic):
        work.slots.fill_(float("nan"))
        paired(work, r, t, 14)
    for arm in ("level", "detail"):
        with desk.field(arm):
            work.slots.fill_(float("nan"))
            paired(work, r, pic, 3)
            changed, _ = paired(work, r, pic, 3, change=reference.change("B"))
            assert changed.feedback[0] == ord("B") - 33


@pytest.mark.parametrize("terminal", surface.STOPS)
@torch.inference_mode()
def test_ties_and_histories(desk, page, terminal, monkeypatch):
    r = desk.app._gate.base
    head = r.net.lm_head
    original = head.forward
    count = 0

    def equal(x):
        nonlocal count
        y = original(x)
        count += 1
        if count % 4:
            y[0, 34:36] = 100
        else:
            y[0, terminal] = 100
        return y

    monkeypatch.setattr(head, "forward", equal)
    work = fast.Workspace(r.net)
    pic = speech.compile_request(
        r, r.compose("Read?"), page, "whole", sight=True
    ).target
    q = speech.compile_request(r, r.compose("Which?"), None, "whole").target
    saved = []
    for arm in ("detail", "level"):
        with desk.field(arm):
            answer, h = paired(work, r, pic, 5)
            assert (
                answer.feedback == (34, 34, 34, terminal)
                and answer.decisions[0].ties == 2
                and answer.complete
            )
            assert all(h)
            saved.append((arm, h, n.clone(h[1])))
    assert not n.same_bits(saved[0][2], saved[1][2])
    for arm, h, old in saved:
        work.slots.fill_(float("nan"))
        assert n.same_bits(h[1], old)
        with desk.field(arm):
            paired(work, r, q, 5, history=h)
            assert n.same_bits(h[1], old)
    with desk.field("detail"):
        stuff, h = paired(work, r, pic, 6, change=reference.change("B"))
        assert stuff.text.startswith("B") and stuff.complete and h[1] is not None


@torch.inference_mode()
def test_rejects_mutation_and_nested_turn(desk):
    r = desk.app._gate.base
    work = fast.Workspace(r.net)
    q = speech.compile_request(r, r.compose("When?"), None, "whole").target

    def nested(*_):
        work.compose(r.net, q, None, 1)

    with pytest.raises(RuntimeError, match="already in use"):
        work.compose(r.net, q, None, 1, nested)
    assert not work._lock.locked()
    with r.net.lm_head.register_forward_hook(lambda *args: None):
        with pytest.raises(RuntimeError, match="no longer fixed"):
            work.compose(r.net, q, None, 2)
    with pytest.raises(ValueError):
        work.compose(r.net, q, None, 513)
    with pytest.raises(RuntimeError):
        work._append(34)
    work.compose(r.net, q, None, 2)
    r.net.lm_head.weight[0, 0] += 1
    with pytest.raises(RuntimeError, match="changed"):
        work.compose(r.net, q, None, 2)


@pytest.mark.parametrize("arm", fast.SUPPORTED)
@torch.inference_mode()
def test_real_page_views_and_branches(desk, page, monkeypatch, arm):
    from equisymbol.compiled_ink import Compiled, access

    head = desk.app._gate.base.net.lm_head
    ordinary = head.forward
    total = 0

    def stop(x):
        nonlocal total
        y = ordinary(x)
        total += 1
        y[0, surface.STOPS[1] if total % 4 == 0 else 47] = 50
        return y

    monkeypatch.setattr(head, "forward", stop)
    engine = Compiled(desk)
    assert engine.about["recurrent"]["capacity"] == fast.MAX
    for attached in (page, None):
        with access(desk, arm) as (reader, _):
            book = n.Notebook(reader)
            p = book.ask("What?", page=attached, mode="whole", sight=True, limit=8)
            old = book.history
            after = book.ask("Again?", mode="whole", follow=True, limit=8)
        first, h = engine.ask(arm, "What?", page=attached, limit=8)
        assert first.export() == p.export()
        assert n.same_bits(h.state.history, old)
        for other in fast.SUPPORTED:
            if arm != other:
                engine.ask(other, "Longer?", limit=8)
                with pytest.raises(ValueError):
                    engine.ask(other, "X", follow=True, history=h)
        with pytest.raises(ValueError):
            engine.ask("plane", "X")
        for _ in range(2):
            a, k = engine.ask(
                arm, "Again?", sight=False, follow=True, history=h, limit=8
            )
            assert a.export() == after.export()
            assert n.same_bits(k.state.history, book.history)
            assert n.same_bits(h.state.history, old)
        with pytest.raises(ValueError):
            engine.ask(arm, "X", follow=True, history=h, page=page)


def test_compiled_option():
    from equisymbol import ilm_memory as m

    assert m.parse(["--serve", "--compiled"]).compiled
    assert not m.parse(["--serve"]).compiled
    with pytest.raises(SystemExit):
        m.parse(["--ask", "Why?", "--out", "fresh-folder", "--compiled"])


@torch.inference_mode()
def test_shared_browser_tabs(desk, monkeypatch):
    from equisymbol import ilm_memory as m
    from equisymbol.compiled_ink import Compiled

    head = desk.app._gate.base.net.lm_head
    ordinary = head.forward
    total = 0

    def stop(x):
        nonlocal total
        y = ordinary(x)
        total += 1
        y[0, surface.STOPS[0] if total % 3 == 0 else 48] = 50
        return y

    monkeypatch.setattr(head, "forward", stop)
    engine = Compiled(desk)
    marks = []
    with m.Room(engine, 0) as room:

        def ask(key, state, arm, follow):
            args = dict(
                op="write",
                arm=arm,
                input={"kind": "text", "value": "Again?" if follow else "Which?"},
                sight=True,
                limit=8,
                mode="ask",
                follow=follow,
                version=state["version"],
                tab=state["tab"],
            )
            item = room.dispatch(key, args, marks.append)
            trace = item["answer"]["trace"]
            assert item["follow"] and item["history_arm"] == arm
            assert trace["execution"] == "shared" and trace["arm"] == arm
            assert bool(trace["reused"]) == follow
            assert "cuts" in item["answer"] and "paragraph" in item["answer"]
            return item

        a = room.dispatch("a", {"op": "hello"}, marks.append)
        b = room.dispatch("b", {"op": "hello"}, marks.append)
        a = ask("a", a, "original", False)
        b = ask("b", b, "level", False)
        with pytest.raises(ValueError):
            ask("a", a, "detail", True)
        ask("a", a, "original", True)
        ask("b", b, "level", True)
        ask("a", room.dispatch("a", {"op": "hello"}, marks.append), "detail", False)
        assert len(room.tabs) == 2
        assert sum(i["event"] == "mark" for i in marks) == 15
