from types import SimpleNamespace
import torch
import pytest
import numpy as np

from research.return_value import course, emit, learning, grade, check, study as s
from equisymbol import number_places as g


def test_untouched_numerals_and_multiple_asks():
    page = "船上有11.5吨铁，港口有7吨铁。"
    a, b = course.choose(page, "总共有几吨？")
    assert a[0][0] == 0 and a[0][1].value == 11500000
    assert b[0][0] == 1 and b[0][1].value == 7000000
    assert a[1] == ("船上有多少吨铁？", "船上有几吨铁？")
    assert b[1] == ("港口有多少吨铁？", "港口有几吨铁？")
    assert all(page[x.start : x.stop] == g.decimal(x.value) for (_, x), _ in (a, b))


@pytest.mark.parametrize(
    "page,question",
    [
        ("库存有5件，明天有5件。", "合计？"),
        ("库存有2件，库存有3件。", "合计？"),
        ("昨天有4件，今天有8件。", "昨天有几件？"),
        ("有8个和6个，还剩4个。", "合计？"),
        ("甲3，乙4。", "合计？"),
    ],
)
def test_reject_repeated_values_templates_and_original_question(page, question):
    assert course.choose(page, question) is None


def test_same_page_different_quantity_gradients():
    kinds = torch.zeros((2, 6), requires_grad=True)
    rows = torch.zeros((2, 3), requires_grad=True)
    support = torch.zeros(2, requires_grad=True)
    script = torch.zeros((2, 2), requires_grad=True)
    out = SimpleNamespace(
        positive=SimpleNamespace(
            log_kind=kinds.log_softmax(1), log_address=rows.log_softmax(1)
        ),
        log_odds=support,
        script=script,
    )
    errors = learning.direct(
        out, torch.tensor([[2, 2, 7, 7], [2, 1, 4, 4]]), torch.ones(2, dtype=torch.long)
    )
    np.testing.assert_allclose(errors.detach(), np.log(36) + 0.1 * np.log(2), rtol=1e-6)
    errors.sum().backward()
    assert (rows.grad < 0).tolist() == [[False, False, True], [False, True, False]]
    assert (
        (support.grad < 0).all()
        and (kinds.grad[:, 2] < 0).all()
        and (script.grad[:, 1] < 0).all()
    )


def test_donor_within_each_group():
    d = dict(
        coverage=dict(test=dict(selected=dict(zip(s.GROUPS, [64, 69, 77])))),
        details=dict(rows=420),
    )
    ids = list(emit.rotation(d))
    assert len(ids) == 210 and sorted(ids) == list(range(0, 420, 2))
    assert [ids[j] for j in [0, 63, 64, 132, 133, 209]] == [2, 0, 130, 128, 268, 266]


def test_numeric_credit_not_sufficient_for_the_evidence():
    ref = dict(label=(g.READ, 3, 3, 3000000))
    alt = dict(label=(g.TOTAL, 1, 2, 4000000))
    answer = dict(
        operation="sum",
        operands=[dict(units=1000000), dict(units=2000000)],
        output=dict(text="3", packet="z"),
    )
    v = check.inspect(dict(parts=dict(cloze=dict(response=answer))), "cloze", ref, alt)
    assert v["hit"] == 1 and v["supported"] == v["swapped"] == 0


def test_intact_limits_and_paired_selection():
    rows = []
    i = 0
    for ix, group in enumerate(s.GROUPS):
        for j in range(10):
            for side in range(2):
                for view in grade.VIEWS:
                    fields = {}
                    for arm in s.ALL:
                        good = view != "moved" and (arm == "cloze" or not ix)
                        fields[arm] = dict(
                            hit=int(good),
                            packet=str(side) if good else None,
                            supported=int(good),
                            swapped=0,
                            status="read" if good else "decline",
                        )
                    rows.append(
                        dict(
                            corpus="switch",
                            i=i,
                            view=view,
                            fields=fields,
                            mate=i ^ 1,
                            kind=group,
                            group=str((ix, j)),
                            ocr=True,
                            category="direct" if side < ix else "arithmetic",
                        )
                    )
                i += 1
    d, e = grade.score_pairs(rows, dict.fromkeys(s.GROUPS, 10))
    keep = {"drop": dict(n=100, retained=80, cloze=75)}
    assert grade.decisions(True, d, e, keep)["release"]
    keep["drop"]["cloze"] = 74
    assert not grade.decisions(True, d, e, keep)["release"]
    keep["drop"]["cloze"] = 75
    e["mixed"]["calculation"]["ci"][0] = 0
    assert not grade.decisions(True, d, e, keep)["release"]
