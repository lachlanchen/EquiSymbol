import numpy as np
from PIL import Image
import torch
from research import grade_stream_extent as score
from research import emit_stream_extent as hold
from research import train_stream_extent as train
from research import grade_stream_entries as base
from radial.stream_dictionary import Reader
from radial.stream_entry_vision import BINS


def test_same_pool_and_scores():
    assert hold.code()
    models = {name: train.network(name).eval() for name in train.ARMS}

    class Fixed(torch.nn.Module):
        def forward(self, x):
            logits = x.new_full((1, BINS), -20.0)
            logits[0, 10] = 0.0
            logits[0, 65] = -5.0
            boxes = x.new_zeros((1, BINS, 8))
            boxes[0, 10] = torch.tensor([0.1, 0.03, 0.2, 0.05, 0.3, 0.03, 0.85, 0.07])
            boxes[0, 65] = torch.tensor([0.1, 0.23, 0.2, 0.25, 0.3, 0.23, 0.85, 0.27])
            return logits, boxes

    models.update(locator=Fixed(), conditional=Fixed())
    rng = np.random.default_rng(6)
    image = Image.fromarray(rng.integers(0, 256, size=(440, 360), dtype=np.uint8))
    from radial.stream_entry_pixels import normalize

    fields = np.stack([normalize(image), normalize(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))])
    options, arms, elapsed = hold.predict(models, "cpu", image, fields)
    assert set(arms) == set(hold.KEYS)
    assert len(options) == 2
    for item in hold.NAMES:
        assert len(arms[item]["options"]) == (2 if item.endswith("-low") else 1)
    reader = Reader(models["locator"], models["balanced"], 0.0)
    official = reader.scores(reader.index(image), fields)
    assert arms["locator"]["scores"] == official["balanced/both"]
    assert arms["locator/pixels"]["scores"] == official["pixels"]
    hold.apply(arms, {name: 2 if name == "conditional" else -2 for name in hold.KEYS})
    assert arms["conditional"]["choices"] == [None, None]
    assert arms["locator"]["choices"] == [0, 0]


def test_cutoff():
    def item(real, score, good=0):
        return {
            "real": real,
            "options": {"candidate": {"choice": 0, "score": score, "quality": {"strict": good}}},
        }

    series = [item(False, 0.01)] * 19 + [
        item(False, 0.50),
        item(True, 0.01, 1),
        item(True, 0.50, 1),
        item(True, 0.6, 1),
    ]
    assert base.threshold(series, "candidate") == 0.5
    assert base.threshold(series[1:], "candidate") == 0.6
    assert base.threshold(series[1:-1], "candidate") == 2.0


def test_bootstrap_reuses_page_draws():
    rows = []
    for b in score.BOOKS:
        for k in train.SPLITS:
            for m in (0, 1):
                for j in range(2 + m):
                    rows.append(
                        dict(
                            real=True,
                            fold=k,
                            book=b,
                            page=m,
                            options={
                                name: dict(hit=int("conditional" in name and m == 0))
                                for name in hold.KEYS
                            },
                        )
                    )
    r = score.paired(rows)
    effect = r["all"]["conditional vs locator"]
    assert effect["n"] == 50 and effect["difference"] == 0.4
    assert effect["interval"][0] < 0.4 < effect["interval"][1]
    assert r["jin-root"]["conditional vs conditional/pixels"]["interval"] == [0, 0]
    assert score.paired(rows[::-1]) == r


def test_thresholds_do_not_cross_folds():
    sample = []
    cuts = []
    for i in (0, 1):
        cuts.append({n: 1.0 - i for n in hold.KEYS})
        for b in (False, True):
            sample.append(
                dict(
                    fold=i,
                    real=b,
                    options={
                        n: dict(score=0.5, choice=0, reachable=int(b), quality=dict(strict=int(b)))
                        for n in hold.KEYS
                    },
                )
            )
    d = score.totals(sample, cuts)["conditional"]
    assert d["n"] == d["absent"] == d["strict_no_threshold"] == 2
    assert d["strict"] == d["false"] == 1


def test_independent_page_replay():
    from research.audit_stream_extent import verify, summary
    from collections import Counter
    import pytest

    verify(0.5, [(0.7, True, 1), (0.5, True, 1)] + [(0.5, False, 0)] + [(0.1, False, 0)] * 19)
    with pytest.raises(ValueError):
        verify(0.5, [(0.7, True, 1), (0.5, True, 1)] + [(0.5, False, 0)] + [(0.1, False, 0)] * 18)
    cohort = []
    index = []
    matrices = []
    rng = np.random.default_rng(94201)
    cuts = [{name: 0.7 for name in hold.KEYS} for _ in train.SPLITS]
    for k in train.SPLITS:
        for volume, book in enumerate(score.BOOKS):
            for page in range(3 + volume):
                for form in ("type", "stream", "photo"):
                    for real in (False, True):
                        short = page != 2
                        index.append((book, page, form, real, short, k))
                        record = dict(
                            fold=k, page=page, form=form, book=book, short=short, real=real, options={}
                        )
                        saved = []
                        for name in hold.KEYS:
                            strict = int(rng.random() > 0.5)
                            quality = dict(
                                row=1, strict=strict, ink_recall=1, ink_precision=0.7, iou=0.65, tight=0
                            )
                            val = rng.random()
                            accepts = val >= 0.7
                            record["options"][name] = dict(
                                choice=0,
                                reachable=1,
                                score=val,
                                quality=quality if real else {},
                                hit=int(accepts and real and strict),
                            )
                            saved.append([val, accepts, 1, 1, 0.65, strict, 0, 1, 0.7])
                        matrices.append(saved)
                        cohort.append(record)
    claim = dict(
        requests=len(cohort),
        pages=35,
        summary=score.summarize(cohort, cuts),
        comparisons=score.paired(cohort),
    )
    counter = Counter()
    summary(index, np.asarray(matrices), claim, counter)
    assert counter["intervals"] == 18 and counter["summaries"] == 104
    claim["summary"]["all"]["conditional"]["false"] += 1
    with pytest.raises(AssertionError):
        summary(index, np.asarray(matrices), claim, Counter())
