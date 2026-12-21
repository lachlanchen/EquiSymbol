import json
from types import SimpleNamespace

import pytest
import torch

from equisymbol import ask_print as app
from equisymbol.repeated_quotation import partition
from equisymbol.open_page import _look, _measure
from equisymbol.alphabet_attention import sequential


@pytest.mark.parametrize("block", [1, 2, 7, 11, 1024])
def test_whole_alphabet_without_its_average(block):
    gen = torch.Generator().manual_seed(554)
    x = torch.randn((14, 16), generator=gen)
    keys = torch.randn((23, 16), generator=gen)
    table = torch.randn((23, 32), generator=gen)
    slots = torch.arange(23)
    gaps = torch.tensor([True, False] * 7)
    ix = torch.tensor([1, 0, 1, 0, 7, 22])
    known = torch.tensor([True, True, True, False, True, True])
    scale = torch.tensor(1.25)
    args = (x, keys, table, scale, slots, gaps)
    a, normal = _measure(*args, 0.82, block)
    observed, selected, _ = sequential(*args, ix, known, 0.82, block)
    h, reduced = partition(*args, 0.82, block)
    assert torch.equal(a, h) and torch.equal(observed[:3], h)
    assert torch.equal(normal.norm, reduced.norm)
    assert torch.equal(reduced.mean, table[selected])
    assert not torch.equal(normal.mean, reduced.mean)
    assert torch.equal(observed[3:], _look(reduced, keys, scale, ix, known))
    assert reduced.bytes() > 0


def test_first_tie_gap_opaque_slot():
    q = torch.tensor([[1.0], [1.0], [0.0]])
    keys = torch.tensor([[0.0], [2.0], [2.0]])
    slots = torch.tensor([0, 9, 7])
    v = torch.tensor([[17.0], [18.0], [19.0]])
    gaps = torch.tensor([False, True, False])
    h, p = partition(q, keys, v, torch.tensor(1.0), slots, gaps, 0.4, 1)
    assert h[:2].tolist() == [[1, 0, 0], [9, 0, -1]]
    assert p.mean[:, 0].tolist() == [18, 17, 17]
    h2, p2 = partition(
        q, keys, torch.zeros_like(v), torch.tensor(1.0), slots, gaps, 0.4, 2
    )
    assert torch.equal(h2, h) and torch.equal(p2.norm, p.norm)
    with pytest.raises(ArithmeticError):
        partition(q, keys * torch.nan, v, torch.tensor(1.0), slots, gaps, 0.4, 1)
    with pytest.raises(ValueError):
        partition(q, keys[:0], v, torch.tensor(1.0), slots, gaps, 0.4, 1)


def test_cli_multiple_questions_without_reopening(tmp_path, monkeypatch, capsys):
    loaded = []

    def restore(a):
        loaded.append("load")
        return object()

    def page(m, p):
        loaded.append(p)
        return SimpleNamespace(page=tuple(p))

    def ask(sheet, q):
        assert sheet.page == ("山", "水")
        loaded.append(q)
        return dict(status="proposed", interval=[0, 1], text=q, score=None), {}

    monkeypatch.setattr(app, "restore", restore)
    monkeypatch.setattr(app, "Sheet", page)
    monkeypatch.setattr(app, "ask", ask)
    out = tmp_path / "demo"
    cmd = ["--text", "山水", "--out", str(out)]
    with pytest.raises(SystemExit):
        app.arguments(cmd)
    cmd += ["--question-text", "Which one?", "--question-text", "下一字？"]
    with pytest.raises(SystemExit):
        app.arguments(cmd + ["--check", "abc.json"])
    app.main(cmd)
    assert loaded == ["load", "山水", "Which one?", "下一字？"]
    assert (out / "001/result.json").exists()
    z = json.loads((out / "index.json").read_text())
    assert z["marks"] == 2 and len(z["replies"]) == 2
    assert json.loads((out / "002/result.json").read_text())["text"] == "下一字？"
    with pytest.raises(SystemExit):
        app.arguments(cmd)


def test_all_input_options_share_one_list(tmp_path):
    p = tmp_path / "i"
    p.write_bytes(b"image")
    args = app.arguments(
        [
            "--text",
            "page",
            "--out",
            str(tmp_path / "x"),
            "--question-image",
            str(p),
            "--question-text",
            "q",
            "--question-glyphs",
            "d.eqg",
            "--question-tokens",
            "[1]",
        ]
    )
    assert [x[0] for x in args.questions] == ["image", "text", "glyphs", "tokens"]
    assert app.question(args.questions[0]) == b"image"
    assert app.question(args.questions[1]) == "q"
