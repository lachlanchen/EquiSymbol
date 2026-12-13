from types import SimpleNamespace as Obj
from threading import RLock
import pytest
from PIL import Image
from radial.stream_facsimile import Pages, untouched
from radial.stream_folio import Folio, Glyph


def glyph(sample):
    return Glyph.from_image(Image.new("RGBA", (3, 4), (17, 4, 38, sample)))


def unverified(folio, kind):
    return Obj(kind=kind, folio=folio, verify=lambda: None)


def frame(_, f):
    return f.fingerprint


def test_no_replacement_under_confident_reading():
    original = glyph(0)
    q = Obj(
        kind="camera",
        original=original.original(),
        view=Obj(sign=Obj(decision="a")),
        folio=Folio((glyph(255),)),
    )
    assert untouched(None, q, frame) == Folio((original,)).fingerprint
    assert untouched(None, q, frame) != frame(None, q.folio)
    q.kind = "columns"
    assert untouched(None, q, frame) is None


def test_independent_hypothesis_and_record_guard():
    a = Folio((glyph(0), glyph(255)))
    b = Folio((glyph(1), glyph(200)))
    j = Obj(transfer=lambda f: (Obj(cells=f), None))
    out = Obj(original=a, examples=b, classes=(3, 4), mass=(0.3, 0.5))
    bone = Obj(draw=lambda c: Obj(cutoff=0.45, original=c.folio, transmit=lambda j: (b, None)))
    p = Pages(bone, Obj(signs=lambda _: out), None, {})
    for name in ["tablet", "rubbing"]:
        item = p.diagram(j, unverified(a, name), frame)
        assert item["view"] == b.fingerprint != item["source"] == a.fingerprint
    out.original = b
    with pytest.raises(ValueError, match="observed position"):
        p.diagram(j, unverified(a, "tablet"), frame)
    out.original = a
    out.mass = (0.2,)
    with pytest.raises(ValueError, match="Unmatched"):
        p.diagram(j, unverified(a, "tablet"), frame)


def test_unsupported_and_large_pages_are_never_first_k_substitutions():
    p = Pages(None, None, None, {})
    f = Folio((glyph(6),) * 1025)
    assert p.diagram(None, unverified(f, "tablet"), None)["mode"] == "original"
    assert p.diagram(None, unverified(f, "columns"), None)["columns"] == 1
    assert p.diagram(None, unverified(f, "camera"), None) is None
    assert p.diagram(None, unverified(Folio(()), "rubbing"), None) is None


def test_failed_attachment_rolls_back(monkeypatch):
    from radial.stream_tablet_camera import Tablet
    from radial.stream_old_print import OldPrint

    old = object()
    a = Obj(guard=RLock(), camera=Obj(detector=old))

    def set_only(agent, *_, **__):
        agent.camera.detector = object()

    def broken(*_, **__):
        assert a.camera.detector is not old
        raise FileNotFoundError

    monkeypatch.setattr(OldPrint, "attach", set_only)
    monkeypatch.setattr(Tablet, "attach", broken)
    with pytest.raises(FileNotFoundError):
        Pages.attach(a)
    assert a.camera.detector is old
