from types import SimpleNamespace
import numpy as np
import pytest
from equisymbol.visual_dialogue import diagram_reader as t
from equisymbol.visual_dialogue import diagram_coupling as d
from equisymbol.visual_dialogue import reading


def test_commands():
    def letters(text, add_special_tokens):
        assert not add_special_tokens
        return [32 + d.ALPHABET.index(text)]

    code = d.Code(SimpleNamespace(encode=letters))
    row = np.zeros(151936, dtype=np.float32)
    for i in range(4):
        row.fill(0.0)
        row[32 + i] = 3
        obs = t.observe(code, row)
        assert obs["command"] == i and obs["raw"] == 32 + i and obs["raw_legal"]
        assert obs["raw_ink"] == obs["command_ink"]
    row[16] = 5
    obs = t.observe(code, row)
    assert obs["command"] == 3 and obs["raw"] == 16 and not obs["raw_legal"]
    row.fill(0)
    row[code.root.stops[0]] = 7
    assert t.observe(code, row)["raw"] == code.root.stops[0]
    row[18] = np.nan
    with pytest.raises(ArithmeticError):
        t.observe(code, row)
    for method, layouts in [
        ("conventional", d.TOGETHER),
        ("crossed", d.CROSSED),
        ("three", d.CROSSED[:3]),
        ("printed", d.CROSSED[:1]),
        ("typed", d.CROSSED[:1]),
    ]:
        for i in d.ORDER:
            bank = np.zeros((len(layouts), 4))
            for k, o in enumerate(layouts):
                bank[k, o.tag[i]] = 1
            decision, marks, _ = t.decide(code, bank, method)
            assert i == decision and reading.channel(marks).spelling() == d.ALPHABET[i]
    with pytest.raises(ValueError):
        t.reduce_scores([np.arange(4)], "three")
