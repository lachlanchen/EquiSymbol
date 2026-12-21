import numpy as np
import pytest
from research.answer_region import record, study as s
from research.visual_dialogue import common as c


def test_masked_observations(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "W", tmp_path)
    monkeypatch.setattr(record, "BLOCK", 2)
    rng = np.random.default_rng(15)
    train = []
    inputs = []
    for i, grid in enumerate(((3, 2), (1, 3), (3, 1))):
        train.append(dict(grid=list(grid), ordinal=i, print="q", rgb="p"))
        inputs.append(
            (
                rng.normal(size=(2, np.prod(grid), record.r.HEADS)).astype("<f2"),
                rng.random(grid),
            )
        )

    def build(reader, z, masks, row):
        data = record.pack(*inputs[row["ordinal"]])
        return data, dict(**row, raw=c.digest(data), bytes=len(data))

    monkeypatch.setattr(record, "entry", build)
    for i in [0, 2]:
        record.batch(None, None, None, train[i : i + 2], i, {"code": "fixed"}, "test")
    files = s.files([k.name for k in tmp_path.iterdir()])
    samples = record.Examples(train, dict(files=files))
    assert len(samples) == 3
    for got, expected in zip(samples, inputs, strict=True):
        assert all(np.array_equal(x, y) for x, y in zip(got, expected, strict=True))
    with pytest.raises(ValueError):
        record.batch(None, None, None, train[:2], 0, {"code": "changed"}, "test")
    with pytest.raises(ValueError):
        list(record.Examples(train[::-1], dict(files=files)))
    with (tmp_path / record.name(2)).open("ab") as fp:
        fp.write(b"bad")
    with pytest.raises(ValueError):
        list(samples)
