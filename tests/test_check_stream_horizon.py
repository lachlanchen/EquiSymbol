"""Short, long, intact and erased image-only paths through the actual release code."""

from __future__ import annotations
import copy
import numpy as np
import pytest
from zipfile import ZipFile
import torch

from radial.stream_glance_reader import Reader, Selector
from radial.stream_folio import Folio, Glyph
from radial.stream_horizon_reader import Horizon
from radial.stream_scroll_reader import Scroll
from research import (
    check_stream_horizon as audit,
    grade_stream_horizon as score,
    time_stream_horizon as timer,
)

run = audit.run


def toy(n):
    return Folio(tuple(Glyph(1, 1, bytes([i % 255, 255 - i % 255, i % 85, 255])) for i in range(n)))


def test_full(tmp_path, monkeypatch):
    torch.manual_seed(462)
    nets = tuple(
        cls(Reader(Selector("shift").eval().requires_grad_(False))) for cls in (Horizon, Scroll)
    )
    readers = [("en", 60), ("zh", 989)]

    def sources():
        for i, (lang, n) in enumerate(readers):
            yield "xquad", lang, i, toy(8), toy(n)

    monkeypatch.setattr(run, "sources", sources)
    monkeypatch.setattr(run, "N", 2)
    info = run.emit(tmp_path, nets)
    records = list(run.load_rows(tmp_path / "answers.gz", info["files"]["answers.gz"]))
    assert len(records) == 4 and info["answers"] == 16
    seen = set()
    labels = []
    cases = []
    with (tmp_path / "features.bin").open("rb") as f, ZipFile(tmp_path / "outputs.zip") as z:
        for (meta, q, p), row in zip(run.requests(), records, strict=True):
            n = len(p)
            a = audit.plane(f, n, 66, row["features"])
            b = audit.plane(f, n, 96, row["control"])
            assert audit.recount(row, a, info["head"], b, z, seen, p) < 1.0e-11
            damaged = copy.deepcopy(row)
            damaged["answers"]["conditional"]["right"] += 1
            with pytest.raises(AssertionError):
                audit.recount(damaged, a, info["head"], b, z, seen, p)
            if meta["condition"] == "intact":
                x = row["answers"]["four"]
                labels.append(
                    (
                        "xquad",
                        meta["lang"],
                        meta["index"],
                        meta["index"],
                        q.fingerprint,
                        p.fingerprint,
                        [(x["left"], x["right"], x["picture"])],
                    )
                )
                cases.append((q, p, row))
    assert len(seen) == info["unique"]
    monkeypatch.setattr(score, "references", lambda: iter(labels))
    marks = list(score.rows(records))
    stats = score.summary(marks, reps=200)
    assert stats["tally"]["intact"]["four"]["exact"] == 2
    assert stats["search"]["legal"] == sum(n * (n + 1) // 2 for _, n in readers)
    with torch.inference_mode():
        timing = timer.measure(nets, cases)
    assert len(timing) == 36 and all(x["address"] and x["ink"] for x in timing)


def test_resampled_questions():
    docs = [41, 41, 41, 38, 5]
    values = [1, 0, 1, -1, 0]
    data = {"d": values}
    result = score.bootstrap(docs, data, 1234)["d"]
    explicit = []
    for sample in np.random.default_rng(score.SEED).integers(3, size=(1234, 3)):
        explicit.append(
            np.mean([x for i in sample for d, x in zip(docs, values) if d == [41, 38, 5][i]])
        )
    assert result["gains"] == 2 and result["losses"] == 1 and result["delta"] == 0.2
    np.testing.assert_array_equal(result["ci"], np.percentile(explicit, [2.5, 97.5]))
