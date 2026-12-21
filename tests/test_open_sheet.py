from concurrent.futures import ThreadPoolExecutor

import pytest

from equisymbol.visual_dialogue import open_sheet as m
from equisymbol.visual_dialogue.reading import restore


pytest_plugins = ["test_shared_reader"]


@pytest.fixture
def reader(loaded):
    loaded.proc.tokenizer.convert_tokens_to_ids = {"<|vision_end|>": 151653}.__getitem__
    return loaded


def comparable(answer):
    return answer.stop, answer.feedback, answer.displayed.payload


@pytest.mark.parametrize("sight", [False, True])
def test_agrees_with_independent_calls(reader, page, sight):
    queries = ["A digit?", "Read."]
    expected = [
        reader.read(q, page=page, mode="full2560", document=False, sight=sight, limit=6)
        for q in queries
    ]
    with m.open_page(reader, page) as sheet:
        assert sheet.storage.bytes > 0

        def ask(i):
            reply = sheet.ask(
                reader.compose(queries[i]), document=False, sight=sight, limit=6
            )
            assert reply.turn.result.reused == sheet.storage.prefix
            assert reply.grids == expected[i].grids
            assert reply.turn.lexical == (not sight)
            return comparable(reply.answer)

        with ThreadPoolExecutor(2) as pool:
            got = list(pool.map(ask, [1, 0, 0, 1]))
        assert got == [comparable(expected[i].answer) for i in [1, 0, 0, 1]]
    with pytest.raises(RuntimeError, match="closed"):
        sheet.ask("closed?")


def test_complete_document(reader, page):
    with m.open_page(reader, restore(page.assets())) as sheet:
        a = sheet.ask("Read?")
        b = reader.read("Read?", page=page, document=True, mode="full2560")
        assert comparable(a.answer) == comparable(b.answer)
        mdata, data = a.export()
        assert mdata["model"]["shared_kv_bytes"] == sheet.storage.bytes
        assert data["answer.eqg"] == b.answer.displayed.payload
        with pytest.raises(ValueError):
            sheet.ask(page)
        assert sheet.ask(page, document=False, limit=3).turn.lexical is False
        with pytest.raises(ValueError):
            sheet.ask("Read?", limit=2)
        with pytest.raises(ValueError):
            sheet.ask("Read?", sight=True)


def test_stale_adapter(reader, page):
    with pytest.raises(ValueError):
        with m.open_page(reader, page, mode="field"):
            pass
    with m.open_page(reader, page) as sheet:
        hook = reader.net.lm_head.register_forward_hook(lambda *a: None)
        try:
            with pytest.raises(RuntimeError, match="Reader changed"):
                sheet.ask("Read?")
        finally:
            hook.remove()
        sheet.close()
        with pytest.raises(RuntimeError, match="closed"):
            sheet.ask("Read?")
