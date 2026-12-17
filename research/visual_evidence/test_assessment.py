"""Exercises on constructed masks and logits only."""

from dataclasses import asdict
import numpy as np
import torch
from types import SimpleNamespace
from radial.stream_folio import Folio, Glyph
from equisymbol.uncertain_page import Field
from . import thresholds as c, stats as m, grade, emit
from .emit import e


def fixture():
    cases = []
    for lang in ("en", "zh"):
        for i in range(6):
            for j in (0, 1):
                shared = dict(
                    kind="dev",
                    language=lang,
                    passage=str((lang, i)),
                    group=str((lang, i)),
                    id=str((lang, i, j)),
                    absent=bool(j),
                    overlap={"earlier_train_run": i == 5},
                )
                answers = {}
                for v in m.CONDITIONS:
                    signals = {}
                    for arm in m.ARMS:
                        cut = arm == m.PRIMARY
                        accepted = not (cut and j)
                        signals[arm] = dict(
                            failure=None, accepted=accepted, exact=not j, spelled=i % 2 == 0 and not j
                        )
                    answers[v] = signals
                cases.append(dict(shared, answers=answers))
    held = [dict(r, kind="retention") for r in cases if not r["absent"]]
    return cases + held


def test_clustered_paired_criterion():
    records = fixture()
    r = m.review(records, reps=200)
    assert r["decision"]["confirm"]
    test = r["summary"]["en"]
    assert test["pairs"] == test["mixed"] == 6
    assert test["paired"]["jpeg"]["pair_successes"][m.PRIMARY] == 6
    assert test["paired"]["clean"]["gains"]["original/all"]["balanced_site"]["ci"] == [0.5, 0.5]
    assert test["no_measured_training"]["count"] == 10
    assert test["overall"]["clean"][m.PRIMARY]["balanced_spelled"] == 0.75
    assert test["overall"]["clean"][m.PRIMARY]["correct_given_issued"] == 1
    # An error never counts as correctly refusing.
    for row in records:
        if row["absent"] and row["language"] == "zh":
            row["answers"]["jpeg"][m.PRIMARY]["failure"] = "camera"
    altered = m.review(records, reps=200)
    assert not altered["decision"]["confirm"]
    assert altered["summary"]["zh"]["overall"]["jpeg"][m.PRIMARY]["negative_choice"] == 0


def test_cluster_duplicates():
    seed = 34
    m0 = m.weights(7, seed, 517)
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.integers(0, 7, size=(517, 7))
    assert np.array_equal(m0[1:], np.stack([np.bincount(line, minlength=7) for line in draws]))
    assert m.interval(np.array([0.3, np.nan, 0.1, 0.9]))["dropped"] == 1


def test_pixels_and_selected_against_original_coverage():
    paper = grade.data.printing.Print("en")
    s = "The picture on paper."
    im, pos = paper.print(s)
    marks = grade.Marks(pos, im.size)
    photo = im.convert("RGBA")
    p = pos[0]
    h, w = p.ink.shape
    boxes = [[p.x, p.y, p.x + w, p.y + h]]
    assert marks.covered(boxes) == {0}
    assert marks.covered(boxes * 2) == {0}
    g = Glyph.from_image(photo.crop(boxes[0]))
    field = Field(photo, np.asarray(boxes), np.array([-1]), np.ones(1), ())
    # Identity of an anonymous crop, without assuming a Unicode reading.
    v = e.Scores(0, 1, 0.0, 3.0, 3.0)
    obs = SimpleNamespace(field=field, question="q")
    rules = dict(calibrated=e.Policy("evidence", 4.0), unconditional=e.Policy("always", None))
    stored = {}

    def put(x):
        d = x.fingerprint
        stored[d] = x
        return d

    record = emit.proposal(obs, (), lambda n: v, rules, put)
    assert record["scores"] == asdict(v) and record["stop"] == "no_evidence"
    assert stored[record["evidence"]] == Folio((g,))
    result = grade.outcomes(
        record,
        rules,
        failed=None,
        n=1,
        photo=photo,
        read_strip=stored.__getitem__,
        marks=marks,
        p=s,
        targets=[[0, 1]],
    )
    assert result["all"]["exact"] and result["all"]["accepted"] and not result["cut"]["accepted"]
    assert not m.indicators(result["cut"])["exact"]


def test_training_side_only_cut():
    items = [
        dict(
            id="q" + str(i),
            question="x",
            passage="a",
            sites=[] if i % 2 else [[0, 1]],
            absent=bool(i % 2),
            language="en",
            overlap={"earlier_train_run": i == 1},
        )
        for i in range(4)
    ]

    class Dataset:
        plans = [[SimpleNamespace(rows=(3, 2, 1, 0))]]

        def __getitem__(self, i):
            assert i == 0
            keys = torch.tensor([[3], [2], [1], [0]])
            p = c.course.batches.Page(
                keys, torch.zeros(4, 2, 18), None, torch.ones(4, 2, dtype=torch.long)
            )
            return p, torch.tensor([[-1], [0], [-1], [0]]), 0

    def model(page, bank):
        assert page.source.flatten().tolist() == [3, 2, 0]
        result = torch.full((3, 2 * 96), -np.inf)
        result[:, 96] = torch.tensor([-1.0, 2.0, 1.0])
        return result

    selected = {i: r for i, r in enumerate(items) if not any(r["overlap"].values())}
    values = c.measure(model, selected, Dataset(), torch.ones(2, 1))
    assert [r["id"] for r in values] == ["q0", "q2", "q3"]
    result = c.candidate(values, "evidence")
    assert result["utility"] == 1 and result["threshold"] == 1
    paired = c.candidate(values, "positive")
    assert paired["utility"] == 0.5 and paired["threshold"] == 0
