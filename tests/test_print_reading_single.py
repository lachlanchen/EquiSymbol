"""A local protocol smoke test. No held inputs and no quality checks."""

from time import perf_counter
from zipfile import ZipFile
import pytest
import numpy as np

from equisymbol.visual_dialogue import layout, printed_question, reading, ink
from research.print_reading import single as u, live_examples as demo
from radial.read_lines import MODEL

pytest_plugins = ["test_visual_dialogue_session"]


def test_types_and_prompts():
    lines = demo.questions(u.PRE)
    assert len(lines) == 6
    assert all(ink.supported(t, serif=x) for t in lines for x in [True, False])
    with pytest.raises(AssertionError):
        u.selected([], [], [])


@pytest.mark.skipif(
    not (MODEL / "vision.json").is_file(), reason="Local optical weights required"
)
def test_api_and_demonstrations(tmp_path, caller, monkeypatch):
    monkeypatch.setattr(demo, "LIMIT", 2)
    monkeypatch.setattr(u.device, "tick", perf_counter)
    caller.detector = layout.detector()
    caller.about = dict(source="fixture", model="random", device="cpu")
    n = len(printed_question.NAMES)
    selector = printed_question.Selector.fit(np.zeros((7, n)), np.zeros((7, 3)))
    readers = u.variants(caller, selector)
    raw = reading.png(ink.snapshot(demo.questions(u.PRE)[0]))
    obs = readers["photo"].observe(raw)
    eye = u.same(obs.inspection.evidence())
    example = dict(limit=2, eye=eye, marks=u.c.digest(obs.marks.assets()["glyphs.eqg"]))
    decision, values = selector.predict(eye["features"])
    seen = set()
    with ZipFile(tmp_path / "fixture.zip", "x") as z:
        records = [
            u.trace_case(
                reader,
                mode,
                (example, dict(selected=decision, values=values), raw),
                z,
                seen,
            )
            for mode, reader in readers.items()
        ]
        assert u.equal(records[0], records[1])
    with ZipFile(tmp_path / "fixture.zip") as z:
        touched = set()
        for row in u.same(records):
            u.output.replay(z, row, touched)
        assert touched == seen
    selected = demo.questions(u.PRE)[:2]
    results = [
        demo.demonstration(readers, q, tmp_path / str(i + 1))
        for i, q in enumerate(selected)
    ]
    tests = demo.browser(readers["photo"], tmp_path, selected, results)
    assert all(all(r["same"].values()) for r in tests)
