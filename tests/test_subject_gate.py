"""Small exact enumeration and gradient parity for the subject decision."""

import itertools
from unittest.mock import patch
import pytest
import torch
from equisymbol.document_eye import subject_gate as sg
from research.subject_gate import questions
from research.subject_gate.train import rate, UPDATES
from safetensors.torch import save
import hashlib


def explicit(mask, p):
    a = []
    b = []
    for row, flags in zip(p, mask, strict=True):
        yes = [i for i, on in enumerate(flags) if on]
        a.append(sum((row[i, 0] for i in yes), row[0, 0] * 0) / max(1, len(yes)))
        products = [
            (row[i, 1:17] * row[j, 17:]).mean()
            for i in yes
            for j in yes
            if i + sg.GAP <= j
        ]
        b.append(sum(products, row[0, 0] * 0) / max(len(products), 1))
    return torch.stack(a), torch.stack(b)


def test_means_and_reverse_gradient():
    torch.manual_seed(2)
    mask = torch.tensor(list(itertools.product([False, True], repeat=6)))
    p = torch.rand(64, 6, 33, dtype=torch.double, requires_grad=True)
    a, b, n = sg.moments(mask, p)
    c, d = explicit(mask, p)
    assert n[0] == 0 and n[-1] == 6
    torch.testing.assert_close(a, c, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(b, d, rtol=1e-12, atol=1e-12)
    g, h = [torch.autograd.grad(z.sum(), p)[0] for z in [a + 5 * b, c + 5 * d]]
    torch.testing.assert_close(g, h, rtol=1e-12, atol=1e-12)


def test_asymmetric_and_index():
    x = torch.zeros(1, 32, 2048)
    x[0, 0, 40] = 32
    x[0, 0, 49] = 33
    x[0, 18, 72] = 44
    ink = sg.eligible(x)
    assert torch.where(ink[0])[0].tolist() == [6, 9]
    p = torch.ones(1, sg.STEPS, 33)
    p[0, 6, 1:17] = 2
    assert sg.moments(ink, p)[1].item() == 2
    assert sg.moments(ink.flip(1), p.flip(1))[1].item() == 1
    with pytest.raises(ValueError):
        sg.eligible(x[:, :, 1:])


def test_restore_without_lexical_bank(tmp_path):
    m = sg.Gate()
    p = tmp_path / "gate.safetensors"
    p.write_bytes(save(m.state_dict()))
    v = sg.Gate.load(p, hashlib.sha256(p.read_bytes()).hexdigest())
    assert not any(z.requires_grad for z in v.parameters())
    with pytest.raises(ValueError):
        sg.Gate.load(p, "0" * 64)


def test_fixed_handler():
    a, b = sg.history.Focus(), sg.history.Focus()
    c = sg.Gate()
    with torch.no_grad():
        for x in c.parameters():
            x.zero_()
    net = sg.RoutedFocus(a, b, c)
    t = torch.full((1, 32, 2048), 88, dtype=torch.uint8)
    with patch.object(b, "forward", wraps=b.forward) as mock:
        assert torch.equal(net(t), a(t))
        mock.assert_not_called()
        c.intercept.fill_(1)
        assert torch.equal(net(t), b.forward(t))
        assert mock.call_count == 2
        assert torch.equal(net(t * 0), a(t * 0))
        assert mock.call_count == 2
    with pytest.raises(ValueError):
        net(torch.cat([t, t]))


def test_shapes():
    for lang in ["zh", "en"]:
        assert len(questions.TWIN[lang]) == len(questions.DIRECT[lang]) == 12
    use = [
        dict(eligible=True, head=chr(i + 0x4E00), ordinal=i, book="x")
        for i in range(23)
    ]
    r = list(questions.prompts(use, ["x"]))
    assert len(r) == 11 * 20 + 2 and sum(x["language"] == "glyph" for x in r) == 46
    assert max(rate(i) for i in range(1, UPDATES + 1)) == 0.002
    assert rate(UPDATES) == pytest.approx(0.0002)


def test_source_pair_resampling():
    from research.subject_gate import grade, check, study as s

    rows = []
    for book in s.h.BOOKS:
        for j in range(10):
            for lang in ["zh", "en"]:
                for k in ["direct", "pair", "glyph"]:
                    for side in range(2):
                        for view in ["camera", "standard"]:
                            if lang == "en" and k == "glyph":
                                continue

                            def success(a):
                                if k == "glyph":
                                    return j % 2
                                correct = (
                                    a == "visual"
                                    or a == "single"
                                    and k == "direct"
                                    or a == "pair"
                                    and k == "pair"
                                )
                                return correct or (j <= 3 and side == 1)

                            rows.append(
                                dict(
                                    book=book,
                                    group=j,
                                    kind=k,
                                    language=lang,
                                    face=view,
                                    appeared=j % 2,
                                    subject=(book, j, side),
                                    grades={
                                        a: {f: bool(success(a)) for f in grade.FIELDS}
                                        for a in s.ARMS
                                    },
                                    second={a: a == "pair" for a in s.ARMS},
                                )
                            )
    report = grade.summary(rows)
    check.verify(rows, report)
    assert report["changes"]["single"]["interval"] == [0.5, 0.5]
    assert grade.decision(dict(new=report, retained=report))["selected"] == "visual"
    assert check.covers([0, 0, 2, 2], [0, 0, 2, 1]) and not check.covers(
        [0, 0, 2, 2], [0, 0, 1, 1]
    )
