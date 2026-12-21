import torch
import pytest
from equisymbol.visual_dialogue import reading_notebook as n, prompt, reading
from radial.stream_folio import Glyph
from PIL import Image

pytest_plugins = ["test_shared_reader"]


@pytest.fixture
def owner(loaded):
    loaded.proc.tokenizer.convert_tokens_to_ids = {
        "<|vision_start|>": 151652,
        "<|vision_end|>": 151653,
    }.__getitem__
    # Allow two unrestricted decisions per request, then force the fixture
    # to stop so that the small randomly initialized model can be continued.
    pos = [0]

    def stop(_, args, out):
        pos[0] += 1
        if pos[0] % 3 == 0:
            out[..., prompt.END] = 400
        return out

    hook = loaded.net.lm_head.register_forward_hook(stop)
    yield loaded
    hook.remove()


def outcome(turn):
    return turn.answer.feedback, turn.answer.displayed.payload, turn.answer.stop


@pytest.mark.parametrize("pictured", [False, True])
def test_follow_then_reopen(owner, page, pictured):
    old = n.Notebook(owner)
    with n.open_sheet.open_page(owner, page) as baseline:
        root = baseline._past
        reference = outcome(baseline.ask("B?", sight=pictured, document=not pictured))
    one = old.ask("X", page=page, sight=pictured)
    assert one.reply.about["opened_page"] and one.reply.turn.result.reused == 0
    assert one.reply.answer.complete
    assert old.storage()["viewed"]
    assert old.storage()["additional_bytes_if_separate"] > 0
    count = old.history.n
    previous = old._state
    for step in range(2):
        turn = old.ask("More.", follow=True, sight=pictured)
        assert turn.reply.turn.result.reused == count
        assert old.history.n > count
        assert turn.reply.turn.result.follow
        assert (
            old.storage()["bytes"]
            == old.history.n * old.storage()["prefix_bytes"] // root.n
        )
        assert n.same_bits(root, old._state.root)
        count = old.history.n
    last = old.ask(
        "B?", page=reading.restore(page.assets()), sight=pictured, document=not pictured
    )
    assert not last.reply.about["opened_page"]
    assert last.reply.turn.result.reused == root.n
    assert outcome(last.reply) == reference
    blank, _ = n.open_sheet.request(
        owner.proc,
        root.content.planes[0],
        owner.inspect("B?"),
        document=not pictured,
        sight=pictured,
    )
    assert old.history.content.ids == blank.ids + last.reply.answer.feedback[:-1]
    assert n.same_bits(root, previous.root)
    info, data = last.export()
    assert data["answer.eqg"] == reference[1]
    old.forget()
    assert (
        old.history is None and old.storage()["bytes"] == old.storage()["prefix_bytes"]
    )
    assert n.same_bits(root, old._state.root)
    old.close()
    assert old.storage()["bytes"] == 0


def test_image_edit_rebuild_and_same_ids(owner):
    book = n.Notebook(owner)
    original = reading.take("2035")
    edited = original.replace(3, reading.spelled("6").cells[0])
    book.ask("a", page=original)
    root = book._state.root
    x = book.ask("b", page=edited)
    assert x.reply.about["opened_page"] and x.reply.turn.result.reused == 0
    assert root.content.ids == book._state.root.content.ids
    assert not n.same_bits(book._state.root, root)
    assert book.ask("b", page=edited, mode="whole").reply.about["opened_page"]
    assert not book.ask("b", page=edited, mode="whole").reply.about["opened_page"]


def test_invalid_and_interrupted(owner, page):
    book = n.Notebook(owner)
    book.ask("hello", page=page)
    saved = book._state
    with pytest.raises(ValueError):
        book.ask("Hi", page=page, follow=True)
    with pytest.raises(ValueError):
        book.ask("a", document=True, sight=True, page=page)
    with pytest.raises(ValueError):
        book.ask("a", follow=1)
    with pytest.raises(ValueError):
        book.ask("Q?", page=page, mode="unknown")
    with pytest.raises(ValueError, match="export"):
        with book.tentative():
            book.ask("Why?", follow=True)
            raise ValueError("export failed")
    assert saved is book._state

    def cancel(i, mark):
        with pytest.raises(RuntimeError):
            book.close()
        book.ask("Reentrant?")

    with pytest.raises(RuntimeError, match="Nested"):
        book.ask("abc", page=page, before_feedback=cancel)
    assert book._state is saved
    with owner.net.lm_head.register_forward_hook(lambda *a: None):
        with pytest.raises(RuntimeError, match="changed"):
            book.ask("abc", page=page)
    assert book._state is saved


def test_cap(owner, page):
    book = n.Notebook(owner)
    book.ask("hi", page=page)
    r = book.ask("No.", page=page, limit=1)
    assert not r.reply.answer.complete and book.history is None
    assert book.storage()["bytes"] == book.storage()["prefix_bytes"] > 0
    with pytest.raises(ValueError):
        book.ask("Why?", follow=True)
    assert book.ask("OK?", page=page).reply.turn.result.reused > 0


def test_mixed_and_unpaged(owner, page):
    book = n.Notebook(owner)
    mark = Glyph.from_image(Image.new("RGB", (32, 46), "darkblue"))
    x = book.ask("Tell me about ", mark, ".", page=page)
    assert x.plan["route"] == "inline" and len(x.reply.grids) == 2
    assert book.ask("Why?", follow=True).reply.turn.result.follow
    y = book.ask("How?")
    assert y.plan["route"] == "readback"
    assert book.page is None and not book.storage()["viewed"]
    assert book.ask("Why?", follow=True).reply.turn.result.follow


def test_bad_cache(owner, page):
    book = n.Notebook(owner)
    book.ask("Hey?", page=page)
    past = book._state.root
    with torch.inference_mode():
        part = n.clone(past)
        part.keys.layers[0].keys.zero_()
        with pytest.raises(ArithmeticError, match="page changed"):
            n.rebase(part, book.history)
        with pytest.raises(ArithmeticError, match="separate"):
            n.memory(part, book.history)
