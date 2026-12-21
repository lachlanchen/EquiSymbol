from contextlib import contextmanager
from types import SimpleNamespace


def test_clock_does_not_acquire_cuda_before_reader(monkeypatch):
    from research.answer_region import writer
    from research.ink_prediction import study
    from research.follow_ink import machine
    from equisymbol import sightline_model

    events = []

    @contextmanager
    def lease(device, arm):
        assert events == ["wall"]
        events.append("owned")
        yield SimpleNamespace(about=dict(arm=arm, adapter_sha256="abc"))
        events.append("released")

    def sync():
        assert "owned" in events and "released" not in events
        events.append("sync")
        return float(len(events))

    monkeypatch.setattr(writer.c, "check", lambda *a: None)
    monkeypatch.setattr(study, "read", lambda *a: dict(weights="abc"))
    monkeypatch.setattr(writer, "perf_counter", lambda: events.append("wall") or 1.0)
    monkeypatch.setattr(sightline_model, "opened", lease)
    monkeypatch.setattr(
        machine, "sample", lambda *a: dict(millijoules=len(events), uuid="same")
    )
    monkeypatch.setattr(machine, "now", sync)
    monkeypatch.setattr(writer.torch.cuda, "synchronize", sync)
    for k in ("max_memory_reserved", "max_memory_allocated"):
        monkeypatch.setattr(writer.torch.cuda, k, sync)
    meta = {}
    with writer.opened(meta, "fixture") as net:
        assert net.about["arm"] == "ink"
    assert events[-1] == "released" and meta["load_s"] == 2 and meta["session_s"] == 2
