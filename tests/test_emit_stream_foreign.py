from types import SimpleNamespace
import pytest
import torch
from radial.stream_factor_code import Factors
from radial.stream_foreign_words import FIRST
from radial.stream_local_words import Bound
from radial.stream_partner import OPEN, CLOSE
from research.stream_foreign_panel import STUDY, choose, LIMIT
from research.emit_stream_foreign import generate, groups, stop


def examples():
    rows = []
    for s, variants in STUDY.items():
        for i in range(3):
            subject = "reading" if "-" in s else s
            g = (subject + "-" + s + "-" + str(i) + "-1") if subject == "reading" else s + "-" + str(i)
            for view in variants:
                rows.append(
                    dict(
                        id=len(rows),
                        group=g,
                        language=s[:2] if subject == "reading" else "zh",
                        cluster=str(i),
                        variant=view,
                        task=subject,
                    )
                )
    return rows


def test_keep_complete_groups_and_never_read_reference():
    rows = examples()
    k, info = choose(iter(rows), 2)
    assert len(k) == 2 * (4 + 5 + 2 * 2 * 2)
    assert info["all_requests"] == 3 * (4 + 5 + 2 * 2 * 2)
    assert all(rows[j]["cluster"] != "2" for j in k)
    assert set(info["groups"].values()) == {2} and set(info["clusters"].values()) == {2}
    with pytest.raises(ValueError):
        choose(iter(rows[:-1]), 2)
    with pytest.raises(ValueError):
        choose([dict(t, cluster="different") if j == 1 else t for j, t in enumerate(rows)])


def test_feedback_for_visual_words_after_padding():
    class D:
        reader = SimpleNamespace(handles=False)

        def generate(self, r, limit, wire, hide, noid):
            assert limit == 64 and hide and not noid and r.prefix
            assert r.length.tolist() == [2, 5]
            wire(0, torch.tensor([CLOSE, FIRST]), torch.tensor([False, False]))
            wire(1, torch.tensor([CLOSE, CLOSE]), torch.tensor([True, False]))
            return [(CLOSE,), (FIRST, CLOSE)]

    p = [Bound((OPEN, FIRST, 32, 8, 14), (), (0,)), None, Bound((OPEN, FIRST), (), (0,))]
    assert list(groups(p)) == [[2, 0]]
    ledger, counts = generate(
        "hidden",
        p,
        D(),
        torch.randn(1, 4),
        SimpleNamespace(code=Factors(FIRST + 128)),
        [dict(id=i + 200, bank="real") for i in range(3)],
    )
    assert [r["stop"] for r in ledger] == ["eos", "capacity", "eos"]
    assert ledger[0]["actions"] == (FIRST, CLOSE) and ledger[1]["id"] == 201
    assert counts["actions"] == 3 and counts["returned_pictures"] == 1 and counts["capacity"] == 1
    assert stop([1] * LIMIT) == "cap"
    with pytest.raises(ValueError):
        stop([1] * 8)
    with pytest.raises(ValueError):
        stop([CLOSE, 3, CLOSE])
