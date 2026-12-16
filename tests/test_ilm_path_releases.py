"""Independent tests on generated marks and a protocol-sized fake score panel."""

import pytest
import torch
from research.glyph_law.paths import score, replay, recount, emit
from research import score_ilm_external as grade


def test_verbs_keep_widths_and_endings():
    left = dict(
        format="v",
        page="s",
        answer="z",
        stop="eos",
        png=None,
        trace=[dict(verb=1, width=1, offset=0, begin=2, end=2, logp=-1.0)],
    )
    right = dict(left, trace=[dict(left["trace"][0], logp=-1.00001)])
    assert replay.same_events(left, right)
    assert not replay.same_events(left, dict(right, stop="limit"))
    right["trace"][0].update(begin=3, end=3)
    assert not replay.same_events(left, right)
    assert [emit.strata(i) for i in (0, 1, 1024, 2047)] == list(emit.PREFIX)


@torch.inference_mode()
def test_exhaustive_expansion():
    torch.manual_seed(281)
    head = emit.paths.law.Shared(torch.randint(256, (37729, 256), dtype=torch.uint8))
    audit = replay.Audit()
    for k in emit.ARMS:
        for t in (0.0, 1.0, 14.0):
            result = emit.paths.shortlist(head, torch.randn(8, 256) * t, k, audit=audit)
            assert (result.nats >= 0).all()
    result = audit.info()
    assert result["contexts"] == 72 and result["exact"]


def synthetic():
    texts = ("The morning opens slowly.", "有风吹来。")
    rows = []
    truth = []
    for c in ("opus", "flores"):
        for j in range(512):
            for ix, language in enumerate(("en", "zh")):
                k = c + str(j)
                rid = k + language
                truth.append(
                    dict(corpus=c, key=k, id=rid, direction=language, answer=texts[ix] + str(j))
                )
    for i, r in enumerate(truth):
        other = truth[1024 * (i // 1024) + (i + 2) % 1024]
        out = {}
        for name in ("one", "two", "four", "assistant", "shared"):
            text = r["answer"] if name in ("four", "assistant") or i % 5 == 0 else "x"
            answer = dict(
                id=r["id"],
                stop="eos" if name != "two" or i % 3 else "cap",
                valid=True,
                text=text,
                lost=0,
            )
            v = dict(
                ink=text,
                answer=answer,
                grades=grade.translated(r, answer, other),
                events=dict(draws=len(text)),
            )
            out[name] = v
            if name in score.WAYS:
                out[name + "_inverse"] = v
        rows.append(
            dict(
                outputs=out,
                id=r["id"],
                key=r["key"],
                corpus=r["corpus"],
                direction=r["direction"],
                donor=other["id"],
            )
        )
    return rows, truth


def test_recount_and_paired_sampling():
    rows, truth = synthetic()
    assert recount.scores(rows, truth) == 8 * 2048
    result = score.estimate(rows, trials=125)
    result["decision"] = score.checks(result)
    assert result["decision"]["passed"]
    assert recount.recount(rows, result, trials=125)["intervals"] == 75
    result["macro"]["differences"]["four_minus_two"]["lo"] += 0.01
    with pytest.raises(AssertionError):
        recount.recount(rows, result, trials=125)
