"""Shared weights never give a non-ink request access to the update."""

from contextlib import contextmanager
from threading import RLock, Event
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import pytest
from equisymbol import coupled as m


class Delta:
    def __init__(self):
        self.in_use = False
        self.applied = 0

    @contextmanager
    def apply_to(self, net):
        assert net == "model" and not self.in_use
        self.in_use = True
        self.applied += 1
        try:
            yield
        finally:
            self.in_use = False


def gate():
    return m.Gate(
        SimpleNamespace(lock=RLock(), net=SimpleNamespace(model="model")), Delta()
    )


def test_cleanup_even_on_callback_exception():
    g = gate()
    with pytest.raises(InterruptedError):
        with g.turn(True):
            assert g.delta.in_use
            raise InterruptedError
    assert not g.delta.in_use and not g.active
    with g.turn():
        assert not g.delta.in_use
        with pytest.raises(RuntimeError):
            with g.turn(True):
                pass
        assert g.active and not g.delta.in_use


def test_serial():
    g = gate()
    pending = Event()

    def normal():
        pending.set()
        with g.turn():
            return g.delta.in_use

    with ThreadPoolExecutor(1) as pool:
        with g.turn(True):
            job = pool.submit(normal)
            assert pending.wait(4) and not job.done()
            with pytest.raises(RuntimeError):
                with g.turn():
                    pass
            assert g.delta.in_use
        assert job.result(timeout=5) is False
    assert g.delta.applied == 1


def test_cross_turn_mixing():
    with pytest.raises(ValueError):
        m.Inspection(
            SimpleNamespace(reading=SimpleNamespace(reply=object())),
            SimpleNamespace(reply=object()),
        )


def test_observation_checks():
    reader = SimpleNamespace(about=dict(adapter_sha256="abc"))
    area = SimpleNamespace(
        reading=SimpleNamespace(
            reply=SimpleNamespace(about=reader.about, grids=((2, 4),))
        )
    )
    word = SimpleNamespace(reader=reader)
    with pytest.raises(ValueError):
        m._both(reader, area, word, None, (4, 2))
    with pytest.raises(ValueError):
        m._both(SimpleNamespace(), area, word, None, (2, 4))


def test_backbone_and_two_existing_views_share_one_delta():
    g = gate()
    eye = SimpleNamespace(eye=object())
    g.base.about = {"arm": "original"}
    g.base.allowed = ()
    g.base.camera = eye
    ink = SimpleNamespace(
        lock=g.base.lock, net=g.base.net, camera=eye, about={"adapter_sha256": "hash"}
    )
    panel = SimpleNamespace(deltas={"ink": g.delta}, model={"updates": {"ink": "hash"}})
    desk = SimpleNamespace(
        reader=g.base,
        photo=SimpleNamespace(panel=panel, _point=SimpleNamespace(reader=ink)),
    )
    active, view = m.instrument(desk)
    assert active.delta is g.delta and view is ink
    ink.lock = RLock()
    with pytest.raises(RuntimeError):
        m.instrument(desk)
