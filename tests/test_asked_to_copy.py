import pytest
from types import SimpleNamespace
from research.asked_to_copy import emit


@pytest.mark.parametrize("lang", ("en", "es", "de"))
def test_same_instruction_and_input(monkeypatch, lang):
    base = emit.prompt.DOUBLE
    h = emit.prompt.IMAGE_ID
    calls = []

    def script(tokenizer, words, lengths):
        calls.append((words, lengths))
        return (0, h, h, h, 2)

    monkeypatch.setattr(emit.prompt, "script", script)
    planes = (SimpleNamespace(length=2), SimpleNamespace(length=1))
    a, b = [emit.prompt_for(None, planes, lang, mode) for mode in (False, True)]
    assert a.planes is planes and b.planes is planes
    assert calls[0] == ([None, None, base], [2, 1])
    assert calls[1] == (
        [None, None, base + " " + emit.project.ASK[lang].strip()],
        [2, 1],
    )
    assert emit.address(a) == emit.address(b)
