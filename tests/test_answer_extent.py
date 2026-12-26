import itertools
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.nn import functional as F

from equisymbol.visual_dialogue import answer_extent as a, prompt
from radial.stream_folio import Folio, Glyph
from research.answer_extent import (
    grade,
    project,
    learning,
    write,
    recount,
    study,
    reenter,
    trial,
    fit,
)


def test_compose_checks_only_marks():
    assert a.visible(Folio(())).getextrema() == ((255, 255),) * 3
    stamp = Image.new("RGBA", (32, 32), "white")
    for i in range(8, 24):
        stamp.putpixel((i, i), (12, 47, 97, 255))

    def image(text):
        return a.visible(Folio((Glyph(32, 32, stamp.tobytes(), text=text),)))

    original = image("x")
    assert original.tobytes() == image("3").tobytes() == image(None).tobytes()
    stamp.putpixel((9, 9), (255, 0, 0, 255))
    assert image("x").tobytes() != original.tobytes()
    with pytest.raises(ValueError):
        a.request(None, None, first=True, written=Folio(()))


def test_keys_reverse_only_question():
    conditions = [
        dict(panel="x", layout="y", condition=msg, question=j, article=42)
        for msg in ("passage_blank", "normal")
        for j in (0, 1)
    ]
    assert len(set(map(project.key, conditions))) == 4
    assert [project.key(r, True) for r in conditions] == [
        project.key(conditions[i ^ 1]) for i in range(4)
    ]

    class Bank:
        def turn(self, parts, pics):
            assert parts[-1] == a.WHOLE
            return dict(ids=[1], planes=pics)

    out = list(
        reenter.follow(
            [dict(c, row=i, shown=str(i)) for i, c in enumerate(conditions)],
            [dict(rgb=str(i)) for i in range(4)],
            list(range(4)),
            Bank(),
        )
    )
    for i, t in enumerate(out):
        assert t["exchanged"]["planes"][1] == i ^ 1
        assert t["own"]["planes"][1] == i
    assert write.PIC == dict(
        complete="bare", visible="own", alone="bare", own="own", exchanged="exchanged"
    )


def test_order_overflow_and_total_rates():
    d = [
        [
            dict(width=121 + 30 * n, row=i, manner=v, target=[2, 3, prompt.END])
            for n in range(4)
            for v in ("bare", "own")
        ]
        for i in range(649)
    ]
    rows = learning.batches(d)
    stats = learning.summary(rows)
    assert len(rows) == 325 and stats["labels"] == 5192 * 3
    assert stats["readings"] == dict(own=2596, bare=2596)
    assert len(rows[-1]) == 8
    for b in rows:
        assert sum(map(len, learning.parts(b))) == len(b)
        for p in learning.parts(b):
            assert max(r["width"] for r in p) * len(p) <= 4096
    assert stats["schedule"] == learning.summary(learning.batches(d))["schedule"]
    with pytest.raises(ValueError):
        list(learning.parts([dict(width=4097)]))
    assert learning.rate(24) == 0.000075
    assert learning.rate(325) == pytest.approx(0.0000075)
    assert trial.l.init is fit.l.init is learning.init
    assert study.STEPS == 325
    assert study.PLAN and study.METHOD
    assert Path(study.R).is_dir()


def test_vocab_gradient():
    torch.manual_seed(0)
    h = torch.randn(69, 5, requires_grad=True)
    head = torch.nn.Linear(5, 151647, bias=False).requires_grad_(False)
    ids = torch.randint(151640, (69,))
    ids[-1] = prompt.PAD + 1
    w = torch.tensor([1 / 3] * 3 + [1 / 66] * 66, dtype=torch.float64)
    sliced, counts = learning.gradients(head, h, ids, w, 2)
    z = head(h)
    z = torch.cat((z[:, : prompt.PAD + 1], z[:, prompt.END : prompt.END + 1]), 1)
    losses = F.cross_entropy(z, ids, reduction="none")
    cost = losses.double().dot(w) / 2
    cost.backward()
    assert counts[0] == pytest.approx(2 * cost.item())
    assert torch.allclose(sliced, h.grad, atol=1e-7, rtol=1e-6)
    assert head.weight.grad is None


def test_endpoints():
    x = ["", "xa", "ax", "a", "xaax", "xaaxw", "z"]
    expect = ["empty", "prefix", "suffix", "interior", "right", "long", "other"]
    assert [a.position_error(s, "xaax") for s in x] == expect
    assert [recount.phase(s, "xaax") for s in x] == expect
    with pytest.raises(ValueError):
        a.position_error("a", "")


def test_primary_requires_four_answers():
    arows = []
    values = {}
    for name, i, q, face in itertools.product(
        grade.MODES, range(96), range(2), grade.draw.LAYOUTS
    ):
        right = name == "own" and (i < 48 or face == "fixed_cells")
        r = dict(
            mode=name,
            article=i,
            q=q,
            layout=face,
            exact=right,
            steps=1,
            page=str(i),
            clear=True,
            size=2,
            stop=True,
            packet=name,
            phase="right" if right else "other",
            rewind=i // 8,
        )
        values[name, i, q, face] = right
        arows.append(r)
    result = grade.analyze(arows[::-1])
    assert result["article_passed"]
    assert list(result["tally"]["own"].values()) == [192, 96, 96, 48]
    count, err = recount.bootstrap(values, result)
    assert count == 36 and err < 1e-12
    arows[-1]["page"] = "different"
    with pytest.raises(AssertionError):
        grade.analyze(arows)


def test_minimum_rewind():
    words = [
        "".join(items) for n in range(5) for items in itertools.product("ab", repeat=n)
    ]
    for x, y in itertools.product(words, repeat=2):
        for d in range(len(x) + 1):
            possible = any(y.startswith(x[: len(x) - cost]) for cost in range(d + 1))
            assert possible == (grade.distance(x, y) <= d)
