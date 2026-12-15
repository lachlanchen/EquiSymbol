import json
import hashlib
import pytest
from radial.ilm import surfaces
from radial.ilm.language import Reply, Lens
from radial.ilm.redraw import FeedbackPen
from radial.stream_folio import Folio
from research.glyph_law import emit


def test_explicit_continuation(tmp_path):
    base = tmp_path / surfaces.LOCAL / "shared" / "writer.safetensors"
    base.parent.mkdir(parents=True)
    base.write_bytes(b"not a real weight")
    release = dict(
        arm="shared",
        initial=surfaces.redraw.WEIGHTS,
        weights=hashlib.sha256(base.read_bytes()).hexdigest(),
        updates=45147,
        active=634132504,
        draws=564935430,
    )
    card = tmp_path / surfaces.PUBLIC / "shared" / "fit.json"
    card.parent.mkdir(parents=True)
    card.write_text(json.dumps(release))

    def validate():
        pin = hashlib.sha256(card.read_bytes()).hexdigest()
        return surfaces._restore(tmp_path, "shared", pin, None)

    assert validate() == (base, release)
    base.write_bytes(b"changed")
    with pytest.raises(ValueError):
        validate()
    base.write_bytes(b"not a real weight")
    for key in ("arm", "initial", "draws", "active", "updates"):
        card.write_text(json.dumps(dict(release, **{key: "wrong"})))
        with pytest.raises(ValueError):
            validate()


def test_reply_provenance(monkeypatch):
    message = Reply(Folio(()), Lens(()), "eos", (), trace={"weights": surfaces.redraw.WEIGHTS})
    monkeypatch.setattr(FeedbackPen, "write", lambda *a, **k: message)
    pen = surfaces.SurfacePen.__new__(surfaces.SurfacePen)
    pen.card = {"weights": "measured"}
    reply = pen.write(Folio(()), project=False)
    assert reply.trace["parent"] == message.trace["weights"] and reply.trace["weights"] == "measured"
    assert not {"exact", "readout"} & vars(pen).keys()


def test_matching_responses_and_anchor(monkeypatch, tmp_path):
    monkeypatch.setattr(emit.src, "PUBLIC", tmp_path)
    monkeypatch.setattr(emit.src, "LOCAL", tmp_path)
    monkeypatch.setattr(emit, "validated", lambda *a: "a")
    task, arm = "translations", "shared"
    rows = [{"id": i} for i in range(4)]
    sig = emit.save_rows(emit.raw(task, arm, task), rows)
    cost = dict(swap=0, allocated=10, cgroup_peak=20, wall_seconds=1)
    data = dict(
        arm=arm, release="s", model="a", binding={}, cost=cost, outputs={task: dict(n=4, file=sig)}
    )
    release = emit.public(task, arm)
    emit.write(release, data)

    def check(seq):
        return emit.verify(task, arm, emit.sha(release), {task: seq}, {})

    assert check(rows) == data
    with pytest.raises(ValueError):
        check(rows[::-1])
    with pytest.raises(ValueError):
        check(rows[:3])
    with pytest.raises(ValueError):
        emit.verify(task, arm, "0" * 64, {task: rows}, {})
    with pytest.raises(AssertionError):
        emit.verify(task, arm, emit.sha(release), {task: rows}, {"changed": True})
