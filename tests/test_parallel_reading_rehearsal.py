from types import SimpleNamespace
import pytest
from research.parallel_reading import fit


def test_skip_whole_steps():
    old = [[[0, 1], [2]], [[3, 4]], [[5], [6, 7]], [[8]], [[9]]]
    assert fit.sequence(4, old, {2, 5}) == [
        (True, 0),
        (True, 1),
        (False, 1),
        (True, 2),
        (True, 3),
        (False, 3),
    ]
    with pytest.raises(ValueError):
        fit.sequence(8, old, {2, 5})
    with pytest.raises(ValueError):
        fit.sequence(5, old, {2, 5})


def test_update_integrity():
    plan = fit.sequence(64, [[[i]] for i in range(32)], set())
    records = [
        dict(
            step=t + 1,
            new=new,
            source_step=j,
            lr=fit.loss.lr(t + 1, len(plan)),
            norm=1.25 if new else 0.4,
            n=16,
            labels=33,
            ce=2.0,
            per_action=1.5,
            fork=2.5 * new,
            above_half=int(new),
            at_branch=1.0 * new,
        )
        for t, (new, j) in enumerate(plan)
    ]
    fit.audit(records, plan)
    assert fit.overview(records)["new"]["clipped"] == 64
    assert fit.overview(records)["rehearsal"]["labels"] == 33 * 32
    records[2]["fork"] = 0.5
    with pytest.raises(ValueError):
        fit.audit(records, plan)


def test_alternating_handles(monkeypatch, tmp_path):
    from contextlib import contextmanager

    active = set()

    @contextmanager
    def op(path, record, step, batch):
        assert path.name == fit.blocks.file(step)
        assert len(batch) == 8 and record == step
        assert step not in active
        active.add(step)
        try:
            yield step
        finally:
            active.remove(step)

    monkeypatch.setattr(fit.blocks, "reader", op)
    monkeypatch.setattr(fit.f, "stream", lambda fd, trunk, cache, t: [(fd, t)])
    monkeypatch.setattr(fit.f, "FOLDER", tmp_path)
    new = SimpleNamespace(schedule=[[[i]] for i in range(24)])
    with fit.Stream(
        new, prefix={"files": {fit.blocks.file(i): i for i in (0, 8, 16)}}
    ) as s:
        for i in (4, 6, 8, 9, 16, 23):
            a = i // 8 * 8
            assert list(s.read(i, None)) == [(a, i)]
            assert active == {a}
    assert not active
