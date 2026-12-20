from hashlib import sha256

import pytest

from equisymbol import print_choice as lens
from research.print_transfer import read, score


def test_registered_camera_cannot_exchange_weights(tmp_path, monkeypatch):
    missing = tmp_path / "other.npz"
    missing.write_bytes(b"")
    actual = lens.camera("choice", None)
    assert lens.parameter_count(actual) == 1747
    assert sha256(lens.WEIGHTS.read_bytes()).hexdigest() == lens.DIGEST
    monkeypatch.setattr(lens, "WEIGHTS", missing)
    with pytest.raises(ValueError, match="Unexpected"):
        lens.camera("choice", None)
    assert lens.parameter_count(lens.camera("photo", None)) == 0


def test_holdout_is_after_the_first_sixteen_and_both_views_reverse():
    panel = [
        dict(view=v, id=f"{g}{i}", frame=str(i) + v, split="test", group=g)
        for g in read.s.GROUPS
        for i in range(256)
        for v in read.frames.VIEWS
    ]
    sample = read.sampled(panel, panel)
    assert sample[0][0]["id"] == "en16" and sample[-1][0]["id"] == "science143"
    assert [read.order(i)[0] for i in range(4)] == [
        "photo",
        "choice",
        "choice",
        "photo",
    ]
    with pytest.raises(AssertionError):
        read.sampled(panel, panel[::-1])


def test_joint_credit_and_changed_mark_guard():
    def answer(good, route):
        raw = "A" if good else "D"
        return dict(
            seconds=1.0,
            position=3,
            marks=raw,
            packet=raw,
            record=dict(
                valid=True, stop="stop", text=raw, visible=raw, feedback=[0, 1]
            ),
            plan=dict(selected=route, used=route, fallback=None),
        )

    refs = {i: "A" for i in range(score.N)}
    panel = [
        dict(
            id=i,
            group="science",
            view=v,
            turns={
                "photo": answer(v == "second", "photo"),
                "choice": answer(True, "marks"),
            },
        )
        for i in refs
        for v in read.frames.VIEWS
    ]
    state = score.combine("science", panel, refs)
    assert state["interval"] == [1.0, 1.0]
    assert state["modes"]["choice"]["both"] == score.N
    assert state["modes"]["photo"]["changed_grade"] == score.N
    by = {k: state for k in read.s.GROUPS}
    assert score.decide(by)["three_groups"]
    panel[0]["turns"]["choice"]["plan"].update(used="photo")
    by["science"] = score.combine("science", panel, refs)
    assert not score.decide(by)["photo_repeat"] and not score.decide(by)["arithmetic"]
