from types import SimpleNamespace

from radial.stream_folio import Folio
from equisymbol import scan_plane, field_system as sys
from research.document_reading.witness import Store
from . import documents, records
from .test_field_system import shape


def test_direct_unknown_and_received_page(tmp_path):
    original = Folio((shape().anonymous(),))
    response = SimpleNamespace(
        left=19,
        right=20,
        evidence=original,
        visual=original,
        probability=0.19,
        boxes=[[4, 5, 20, 21]],
        spelling=lambda: records.Lens((None,)),
    )
    data = sys._quotation(response)
    file = tmp_path / "ink.zip"
    with Store(file, True) as w:
        row = records.record(dict(camera="lines", logit=-2, **data), w)
        reading = dict(
            status="ok",
            stop="interval",
            camera="scan",
            logit=1.0,
            start=0,
            end=1,
            changed=[],
            text=scan_plane.UNKNOWN,
            original=original,
            visual=original,
            locations=[[4, 5, 20, 21]],
            codes=scan_plane.project(original.cells),
            unknown=[0],
        )
        doc = records.record(reading, w)
    with Store(file) as w:
        records.verify(w, row)
        records.verify(w, doc)
    assert row["original"] == doc["original"] and row["text"] is None
    assert row["unknown"] == [0] and doc["text"] == scan_plane.UNKNOWN
    assert records.old_match(
        row,
        dict(
            error=None,
            left=19,
            right=20,
            score=0.19,
            evidence=row["original_flow"],
            visual=row["visual_flow"],
            spelling=None,
            holes=[0],
        ),
    )


def test_forced_success_never_changes_automatic_result(tmp_path):
    def decide(q, view, *, erased=False):
        assert q == "test" and erased
        return dict(
            camera=view.camera,
            logit=view.logit,
            status="no_words" if view.camera == "scan" else "width",
            stop="missing",
            text="",
        )

    with Store(tmp_path / "view.zip", True) as w:
        expected = dict(camera="scan", logit=1.5)
        x = records.predictions(
            SimpleNamespace(read_view=decide), w, expected, b"", "test", intended="lines", erase=True
        )
        assert records.programmed(x)["status"] == "width" and x["auto"]["status"] == "no_words"
        y = records.predictions(
            SimpleNamespace(read_view=decide), w, expected, b"", "test", intended="scan", erase=True
        )
        assert set(y) == {"auto"} and x["auto"] == records.programmed(y)
    routes = documents.measures(
        [dict(page=i, pixels="same") for i in [1, 1, 2]], {1: expected, 2: expected}
    )
    assert routes == dict(pages=2, images=1, recognized=1, request_routes={"scan": 3})
