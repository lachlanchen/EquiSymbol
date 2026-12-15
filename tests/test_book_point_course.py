"""No original pages, models or labels are loaded here."""

import pytest
import numpy as np
import torch
from collections import Counter
from research.ilm_book_training import steps, page, POSITIVES, SIZE, MAX_KEY
from research.train_book_point import summary
from radial.ilm.point_learning import Apprentice, optimizer, update


def test_visits():
    pages = [dict(part="fit", cases=list(range(n))) for n in [1, 4, 10]]
    a = list(steps(pages, 3))
    assert a == list(steps(pages, 3)) and a != list(steps(pages, 3, 67))
    assert len(a) == 15
    counts = Counter((e, j, t) for e, j, group in a for t in group)
    assert all(0 < len(r) <= 2 * POSITIVES for _, _, r in a)
    assert len(counts) == 90 and all(k == 1 for k in counts.values())
    pages[0]["part"] = "test"
    with pytest.raises(ValueError):
        list(steps(pages, 3))


def test_teach():
    n = 23
    p = 6
    z = np.arange(n, dtype=np.int32)
    rng = np.random.default_rng(12)

    def ink(*size):
        return rng.integers(256, size=size, dtype=np.uint8)

    x = dict(
        phase=ink(n, SIZE),
        rate=ink(n, SIZE),
        phase_lines=(z > 10).astype(np.int32),
        rate_lines=z // 8,
        first=z,
        second=z,
        pairs=np.ones((n, 2), dtype=np.int32),
        query=ink(2 * p, 1, MAX_KEY, SIZE),
        length=np.full((2 * p,), 4),
        answers=np.array([[0, 2]] * p + [[-2, -2]] * p),
    )
    meta = dict(phase=n, rate=n, cases=list(range(p)), part="fit")
    data = page(x, meta, "cpu")
    schedule = list(steps([meta], 2))
    for arm in ("fixed", "learned", "predict"):
        pupil = Apprentice(arm)
        opt = optimizer(pupil)
        for i, (_, _, take) in enumerate(schedule, 1):
            item = data.batch(torch.tensor(take))
            counts = summary(update(pupil, opt, item, i, len(schedule)).tolist())
            assert counts["loss"] > 0 and counts["grad"] > 0 and counts["extra"] > 0
    with pytest.raises(ValueError):
        page(x, dict(meta, part="dev"), "cpu")
    x["answers"][0, 0] = 10 * 32 + 1
    with pytest.raises(ValueError):
        page(x, meta, "cpu")
