"""Independent procedure agreement on generated scenes and strict boundaries."""

import numpy as np
import pytest
import torch

from equisymbol.visual_dialogue import surround_reading as m
from research.surround_reading import emit, result, recount, study as s
from research.word_binding import score
from research.glyph_reentry.recount import compare


def test_cluster_size_and_gate():
    rows = []
    gen = np.random.default_rng(2026)
    for j in range(67):
        outcomes = {}
        for tag in (*emit.LABELS, "prior"):
            ov = gen.random()
            ended = bool(gen.integers(2))
            exact = ended and bool(gen.integers(2))
            outcomes[tag] = score.outcome(ov, exact, ended)
        rows.append(dict(image=j // 4 if j < 28 else j, outcomes=outcomes))
    assert len(rows[0]["outcomes"]) == 28
    a, b = result.intervals(rows, 701), recount.paired(rows, 701)
    assert len(a) == 144 and compare(a, b) < 1e-12
    tag = "1200454/separation"
    stats = {"all": {"arms": {tag: {"hit": 909, "joint": 633}}}}
    for k in a:
        a[k]["low"] = 0.01

    def check(full=101):
        p = dict(total=1, full=full)
        x = result.gates(stats, a, p)
        assert x == recount.verify(stats, a, p)
        return x

    assert all(check().values()) and not check(100)["size"]
    a["mean/difference/hit"]["low"] = 0
    row = check()
    assert not row["law"] and row["local"]
    a["1200454/rotated/joint"]["low"] = 0
    assert not check()["first_local"] and check()["local"]
    a["mean/marks/joint"]["low"] = -0.01
    assert not check()["local"]
    stats["all"]["arms"][tag]["joint"] = 632
    assert not check()["ahead"]


@pytest.mark.parametrize("n", [2, 4])
def test_blinding_and_appearance(n):
    torch.set_num_threads(1)
    torch.manual_seed(55)
    model = m.Reader().eval()
    nets = {i: dict.fromkeys(m.ARMS, model) for i in s.SEEDS}
    d = m.prior.VISUAL
    sheet = torch.randn(1, 4, d + 20) * 0.1
    sheet[..., d : d + 4] = torch.tensor(
        [
            [0.0, 0.0, 0.3, 0.8],
            [0.6, 0.6, 1.0, 1.0],
            [0.1, 0.2, 0.3, 0.7],
            [0.3, 0.1, 0.6, 0.7],
        ]
    )
    query = torch.randn(1, 3, d)
    intact = (sheet, query, torch.tensor([n]), torch.tensor([3]))
    erased = (*intact[:3], torch.tensor([0]))
    other = (sheet, torch.randn_like(query), *intact[2:])
    batches = {"intact": intact, "exchanged": other, "erased": erased}
    src = torch.randn(1, m.GRID**2, m.D)
    with torch.inference_mode():
        values = emit.decisions(nets, batches, src)
        assert values.shape == (27, n)
        for k, v in zip(emit.LABELS, values, strict=True):
            name = k.split("/")[1]
            extras = m.context(
                src,
                sheet,
                name if name in m.ARMS else "separation",
                rotate=name == "rotated",
            )
            direct = model(*batches.get(name, intact), extras)[0, :n]
            np.testing.assert_equal(v, direct.numpy())
        src[0, 0, :] = torch.nan
        with pytest.raises(ArithmeticError):
            emit.decisions(nets, batches, src)


def test_tie_and_pixel_alias():
    refs = [
        {"image_id": 9, "name": name, "box": box}
        for name, box in [("a", [0, 0, 4, 4]), ("a", [1, 1, 5, 4]), ("b", [5, 0, 9, 4])]
    ]
    rows = [
        dict(
            arms={
                tag: dict(box=refs[i]["box"])
                for tag, i in (("exchange", 2 - j), ("self", j))
            }
        )
        for j in range(3)
    ]
    assert recount.pairs(rows, refs) == dict(
        n=1,
        arms={"self": dict(both=1, reversed=0), "exchange": dict(both=0, reversed=1)},
    )
    r = dict(spell=[10, 37, 36], box=[0, 0, 2, 4])
    assert recount.optical.mark(r, refs[0]) == score.outcome(0.5, True, True)
    r["spell"] = [10]
    assert recount.optical.mark(r, refs[0]) == score.outcome(0.5, False, False)
