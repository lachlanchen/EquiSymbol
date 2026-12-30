import pytest

from research.screen_energy import select, emit, readers
from collections import Counter


def source(i, label="wiki"):
    return dict(
        id=str(i),
        document=i,
        paragraph=0,
        passage=str(i) * 60,
        questions=["where" + str(i), "why" + str(i)],
        corpus=label,
        cluster=label + str(i),
    )


def test_exclusions():
    sample = [source(i) for i in range(1, 7)]
    sample[1]["passage"] = "xx" + "1" * 47 + "yy"
    sample[2]["questions"][0] = "Where1!"
    sample[3]["cluster"] = "wiki1"
    selected, _ = select.choose(
        sample, [source(1)], {}, dict(wiki=Counter(), reddit=Counter())
    )
    assert sorted(v["document"] for v in selected) == [4, 5, 6]
    assert all(v["cluster"] != selected[v["partner"]]["cluster"] for v in selected)


def test_requests():
    rows = []
    for k in ("wiki", "reddit"):
        for _ in range(2):
            i = len(rows)
            rows.append(dict(**source(i, k), ordinal=i, partner=i ^ 1))
    images = [
        dict(
            id=d["id"],
            view=g,
            index=j,
            images=[dict(sha=f"{j}:{g}:{a}") for a in [0, 1, 2]],
        )
        for g in ("page", "phone")
        for j, d in enumerate(rows)
    ]
    items = emit.items(rows, images)
    assert [len(items[k]) for k in ("warm", "intact", "other")] == [4, 16, 4]
    for j, r in enumerate(items["other"]):
        assert r["page"] == f"{j^1}:phone:0" and r["question"] == f"{j}:phone:1"


def test_model_count():
    import torch

    a = torch.nn.Linear(4, 5, bias=False)
    b = torch.nn.Linear(4, 5)
    b.weight = a.weight
    assert readers.ledger(dict(a=a, b=b, c=b))["parameters"] == 25


def test_stopped_output():
    class Stub:
        tokenizer = None

        def decode(self, ids, **kw):
            return str(ids)

    p = Stub()
    p.tokenizer = p
    assert readers.gen.decode(p, [5, 8], [8])["text"] == "[5]"
    with pytest.raises(ValueError):
        readers.gen.decode(p, [8, 5, 8], [8])
    assert readers.gen.decode(p, [5] * 96, [8])["stop"] == "limit"


def test_localization():
    from research.screen_energy import verify as v

    body = "The eye, the Eye"
    boxes = [(i + 0.5, 1) for i in range(len(body))]
    ann = [dict(text="Eye", answer_start=13)]
    for a, b, score in [(13, 16, 1), (4, 7, 0), (10, 16, 0)]:
        assert v.check_match("eye", body, ann, [(a, 0, b, 2)], boxes) == (1, 1.0, score)
    assert v.check_match("blue eye", body, ann, [], []) == (0, 2 / 3, 0)


def test_estimates():
    from research.screen_energy import grade, verify, study

    rows = []
    for i in range(12):
        for part, j, k in (
            ("intact", 0, "page"),
            ("intact", 0, "phone"),
            ("intact", 1, "page"),
            ("intact", 1, "phone"),
            ("other", 0, "phone"),
        ):
            z = {}
            for ix, arm in enumerate(study.ARMS):
                w = int(part == "intact" and (i + j + ix) % 5 > ix)
                z[arm] = dict(
                    exact=w,
                    answered=1,
                    present=1,
                    physical=w,
                    f1=w * 0.75,
                    ns=(i + ix * 20 + 10) ** 2,
                )
            rows.append(
                dict(
                    position=i,
                    part=part,
                    slot=j,
                    view=k,
                    corpus="wiki" if i < 4 else "reddit",
                    cluster=str(i // 2 if i < 4 else i),
                    arms=z,
                )
            )
    summary = grade.statistic(*grade.matrix(rows))
    assert verify.repeat(rows, {"measurements": summary})["intervals"] == 129
    assert summary["all"]["difference"]["8b"]["ratio"]["lo"] > 1
    assert summary["all"]["measured"]["lines"]["paired"]["lo"] > 0
    summary["all"]["difference"]["2b"]["ratio"]["value"] -= 0.01
    with pytest.raises(AssertionError):
        verify.repeat(rows, {"measurements": summary})
