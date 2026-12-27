"""Event probability, selection and refusal semantics on small real tensor paths."""

import math
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from PIL import Image
from equisymbol.ink_span.answer import Answer
from equisymbol.empty_interval import margins, decide, Reader
from research.empty_interval import fit, calibrate, grade, reserve


def test_normalization_and_all_gradients():
    torch.manual_seed(49)
    logits = torch.randn(4, 10, 2, dtype=torch.double, requires_grad=True)
    sites = [(2, 8), (3, 9), (4, 5), (4, 9)]
    valid = torch.tensor(
        [[startpos <= i < r for i in range(10)] for startpos, r in sites]
    )
    targets = [[(0, 0), (2, 3)], [], [(0, 0)], []]
    padded = torch.full((4, 2, 2), -1, dtype=torch.long)
    brute = []
    for i, ((startpos, r), events) in enumerate(zip(sites, targets, strict=True)):
        if events:
            padded[i, : len(events)] = torch.tensor(events)
        term = logits[i, 0].sum().exp()
        visible = {
            (j - startpos, k - startpos): (logits[i, j, 0] + logits[i, k, 1]).exp()
            for j in range(startpos, r)
            for k in range(j, min(j + 3, r))
        }
        mass = sum(visible[t] for t in events) if events else term
        brute.append(-0.5 * (mass / (term + sum(visible.values()))).log())
    expected = torch.stack(brute).mean()
    loss, info = fit.loss(logits, valid, padded, 3)
    assert info[2] == 2
    torch.testing.assert_close(loss, expected)
    gradients = torch.autograd.grad(loss, logits)[0]
    torch.testing.assert_close(gradients, torch.autograd.grad(expected, logits)[0])
    assert torch.count_nonzero(gradients[:, 0]) == 8 and torch.isfinite(gradients).all()
    assert (gradients[[1, 3], 0] < 0).all() and (gradients[[0, 2], 0] > 0).all()


def test_empty_can_reverse_the_answer_at_equal_conditional_law():
    scores = np.zeros((8, 2))
    scores[3:7, 0] = [-1.0, -2.0, -4.0, -3.0]
    a = margins(scores, 3)
    scores[3:7, 0] += 2
    b = margins(scores, 3)
    assert a["span"] == b["span"] == [0, 1]
    assert a["confidence"] == b["confidence"] and a["empty"] < 0 < b["empty"]
    assert math.exp(a["confidence"]) == pytest.approx(
        1 / (4 + 3 / math.e + 2 / math.exp(3) + 1 / math.exp(2))
    )


def test_legal_interval_only():
    z = np.zeros((10, 2))
    z[4:9] = [[1, -1], [0, 0], [0, 0], [0, 0], [0, 1]]
    score = margins(z, 4, 3)
    assert score["span"] == [0, 2]
    assert score["energy"] == 1
    z[0, 1] = np.nan
    with pytest.raises(ValueError):
        margins(z, 4)


def test_no_phantom_answers():
    raw = Answer(
        "complete", [(0, 0, 1, 1)], [], None, (0, 1), 0.0, b"eqg", b"png", [{}]
    )
    for method in ("confidence", "zero", "empty"):
        x = decide(raw, {"empty": 0.0, "confidence": 0.0}, method, 0.0)
        assert x.status == "empty" and x.span is x.png is x.eqg is x.places is None
    invalid = Answer("no_question", [], [], None)
    assert decide(invalid, {}, "empty", 0.0) is invalid


def test_no_score_capture_leak_after_error():
    class Net:
        language = SimpleNamespace(reader=torch.nn.Identity())

        @classmethod
        def read(cls, v):
            cls.language.reader((None, torch.zeros(1, 6, 2)))
            if v:
                raise ValueError("camera")
            return Answer(
                "complete", [(0, 0, 2, 2)] * 2, [(0, 2, 1, 3)], None, (0, 1), 0.0
            )

    camera = Reader(Net)
    with pytest.raises(ValueError):
        camera.read(True)
    assert not Net.language.reader._forward_hooks
    assert (
        camera.read(False).status == "empty" and not Net.language.reader._forward_hooks
    )


def test_calibrated_threshold_does_not_credit_failed_read():
    def r(q, a, ok=True):
        return dict(stats={"empty": q}, absent=a, match=not a and ok, valid=ok)

    ys = [r(1, False), r(-1, False), r(0, True), r(-2, True), r(3, True, False)]
    t = calibrate.choose(ys, "empty")
    assert (t["correct"], t["refused"], t["threshold"]) == (2, 1, -2.0)
    zs = ys[:2] + [r(1, True), r(1, True)]
    assert calibrate.choose(zs, "empty")["threshold"] < -1


def test_threshold_tie_at_equal_class_frequency():
    rows = [
        dict(absent=a, stats={"confidence": -1.0}, match=not a, valid=True)
        for a in (True, False)
    ]
    assert calibrate.choose(rows, "confidence")["issued"] == 2


def test_exposure_rejection_independent_of_targets():
    paragraph = "x" * 63 + "y"
    docs = [
        dict(passage=paragraph, question="who"),
        dict(passage="z", question="where"),
    ]
    reject = reserve.match_earlier([dict(p=paragraph + "p", q="where")], docs)
    assert [reject(d) for d in docs] == ["window_shared", "question_shared"]


def test_source_geometry_restricts_the_occurrence():
    image = Image.new("L", (64, 32), 255)
    image.putpixel((3, 4), 0)
    image.putpixel((49, 4), 0)
    p = [[0, 0, 32, 32], [32, 0, 64, 32]]
    marks = [SimpleNamespace(box=b, role=1, offset=i) for i, b in enumerate(p)]
    test = dict(absent=False, sites=[[1, 2]])
    assert calibrate.hit(
        test, dict(status="complete", passage=p, span=[0, 1]), image, marks
    ) == (False, True)
    assert calibrate.hit(
        test, dict(status="complete", passage=p, span=[1, 2]), image, marks
    ) == (True, True)


def test_whole_document_resampling(monkeypatch):
    monkeypatch.setattr(grade, "DRAWS", 200)
    cases = []
    for i in range(4):
        for absent in (True, False):

            def response(arm):
                a = arm == "empty" and absent
                return dict(
                    status="empty" if a else "complete",
                    correct=not absent,
                    feasible=not absent,
                    abstained=a,
                    issued=not a,
                )

            cases.append(
                dict(
                    group=i,
                    absent=absent,
                    prints=[{k: response(k) for k in grade.n.ARMS}] * 2,
                )
            )
    d = grade.paired(cases)
    assert d["families"] == 4
    assert d["contrasts"]["empty_minus_original"]["balanced"]["interval"] == [0.5, 0.5]
    assert (
        d["metrics"]["empty"]["error_issued"] == 0
        and d["metrics"]["original"]["error_issued"] == 0.5
    )


def test_stamp_and_ink_column_agree_on_both_layouts():
    from research.ink_span import sheets
    from research.empty_interval import recount
    from research.empty_interval.study import s
    from research.visual_dialogue.common import digest

    for style in s.STYLES[:2]:
        params = dict(absent=False, sites=[[3, 5]])
        page, marks = sheets.form("上午是上午", "下班了嗎", style)
        p = [m.box for m in marks if m.role == 1]
        for i, expected in ((0, False), (3, True)):
            hit = calibrate.hit(
                params, dict(passage=p, span=[i, i + 2], status="complete"), page, marks
            )
            paste = Image.new("L", page.size, 255)
            for box in p[i : i + 2]:
                paste.paste(page.crop(box), box)
            assert (
                (digest(paste.tobytes()) in recount.targets(params, page, marks))
                == expected
                == hit[0]
            )


def test_replay_ties_and_bootstrap_verifier():
    from research.empty_interval import recount

    truth = []
    items = []
    scores = []
    rng = np.random.default_rng(12)
    for i in range(48):
        label = bool(i % 2)
        truth.append(dict(group=i // 4, absent=label))
        for v in (0, 1):
            score = int(rng.integers(-4, 5))
            match = not label and bool(rng.integers(0, 2))
            stats = {"confidence": score - 4, "empty": score}
            scores.append(dict(absent=label, match=match, valid=True, stats=stats))
            items.append(
                (
                    dict(answer=dict(status="complete"), scores=stats, actions={}),
                    label,
                    match,
                )
            )
    settings = {
        k: calibrate.choose(scores, k)["threshold"] for k in ("confidence", "empty")
    }
    assert all(recount.cutoff(items, k) == v for k, v in settings.items())
    trials = []
    for actor in ("original", "new"):
        for idx, (entry, label, hit) in enumerate(items):
            names = (
                ["original"]
                if actor == "original"
                else ["empty", "confidence", "zero", "always"]
            )
            a = {k: recount.status(entry, k, settings) for k in names}
            entry["actions"].update(a)
            trials.append(
                dict(
                    id=idx // 2,
                    model=actor,
                    group=idx // 8,
                    print=idx % 2,
                    match=hit,
                    absent=label,
                    possible=hit,
                    valid=True,
                    training_overlap=False,
                    actions=a,
                )
            )
    profile = grade.paired(list(grade.merge(trials)))
    assert recount.tally(items + items, truth, profile, settings) == 18
