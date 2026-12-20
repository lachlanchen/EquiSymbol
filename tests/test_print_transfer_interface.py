"""Restored optical weights and two visible questions with the small CPU decoder fixture."""

from time import perf_counter
from zipfile import ZipFile

from research.print_transfer import read
from equisymbol import reading as api
from equisymbol.visual_dialogue import printed_question, ink, reading

pytest_plugins = ["test_visual_dialogue_session"]


def test_question_image_and_selector_do_not_change_unlabelled_pixels(
    tmp_path, caller, monkeypatch
):
    monkeypatch.setattr(read.device, "tick", perf_counter)
    caller.about = dict(model="fixture", device="cpu")
    caller.detector = None
    eye = printed_question.Eye()
    readers = {
        mode: api.Reader(caller, camera=read.lens.camera(mode, eye))
        for mode in read.ORDER
    }
    selector = readers["choice"].camera.selector
    seen = set()
    outputs = []
    with ZipFile(tmp_path / "raw.zip", "x") as out:
        for text in (
            "Where is the new school?",
            "一盒十二支铅笔，买三盒一共有多少支？",
        ):
            image = reading.png(ink.snapshot(text))
            original = readers["photo"].observe(image)
            x = dict(
                limit=3,
                eye=read.same(original.inspection.evidence()),
                marks=read.c.digest(original.marks.assets()["glyphs.eqg"])
                if original.marks
                else None,
            )
            method, values = selector.predict(x["eye"]["features"])
            proposal = dict(selected=method, values=values)
            records = [
                read.produce(reader, arm, x, proposal, image, out, seen)
                for arm, reader in readers.items()
            ]
            for part in reading.PAGE:
                assert len({r["files"]["question/" + part] for r in records}) == 1
            outputs.extend(records)
    keys = set()
    with ZipFile(tmp_path / "raw.zip") as f:
        for item in outputs:
            read.output.replay(f, item, keys)
    assert keys == seen
