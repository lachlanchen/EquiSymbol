from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from equisymbol import writer
from equisymbol.continuation import Continuation, History
from equisymbol.ink_view import decision_indices, inspect_ink
from radial.ilm.checkpoint import CheckpointPen, identify
from radial.ilm.language import Lens, Reply
from radial.stream_folio import Folio
from radial.stream_written_page import square


def header(tmp_path, *keys):
    path = tmp_path / "probe.safetensors"
    save_file({k: torch.ones(1) for k in keys}, path)
    return path, sha256(path.read_bytes()).hexdigest()


def test_header_and_external_pin(tmp_path):
    for k, name in (
        ("paint.rows.weight", "dense"),
        ("paint.root.weight", "shared"),
        ("paint.paint.0.weight", "address"),
    ):
        file, pin = header(tmp_path, k)
        assert identify(file, pin) == name
        with pytest.raises(ValueError):
            identify(file, "0" * 64)
    with pytest.raises(ValueError, match="projection"):
        CheckpointPen(file, pin)
    for names in (("paint.root.weight", "paint.rows.weight"), ("other",)):
        with pytest.raises(ValueError):
            identify(*header(tmp_path, *names))
    file.write_bytes(b"no tensors")
    with pytest.raises(ValueError):
        identify(file, sha256(file.read_bytes()).hexdigest())


class Stub:
    """Serialization fixture, with a variable-width input return and a new mark."""

    digest = "5" * 64
    parameters = 7

    def write(self, q, p, **options):
        mark = square(bytes(range(256)))
        self.events = ["stamp", "field", 2, "lookup"]
        self.seen = options
        return Reply(
            Folio((mark, q.cells[0], q.cells[1])),
            Lens((None,) * 3),
            "eos",
            (
                dict(action="draw"),
                dict(action="lift", field="question", position=0),
                dict(action="lift", field="question", position=1),
            ),
            trace=dict(
                weights=self.digest,
                boundaries=dict(format="ink-events/1", events=self.events),
                renderer="shared",
                feedback="pictures",
                readback="exact" if options["project"] else "none",
            ),
        )


def payload(body):
    start = body.index("%%REPORT%%") if "%%REPORT%%" in body else body.index('id="report"')
    first = body.index("{", start)
    return json.JSONDecoder().raw_decode(body[first:])[0]


@pytest.mark.parametrize("private", [True, False])
def test_visual_record_and_continue(tmp_path, monkeypatch, private):
    pen = Stub()
    pipe = Continuation(pen)
    monkeypatch.setattr(writer, "load", lambda *args, **kwargs: pipe)

    def run(folder, *other):
        params = [
            "--weights",
            "none",
            "--sha256",
            pen.digest,
            "--question",
            "AB",
            "--output",
            str(folder),
            *other,
        ]
        return writer.run(writer.parser().parse_args(params))

    out = tmp_path / "original"
    result = run(out, *(["--pictures-only"] if private else []))
    assert result["writer"] == "shared"
    assert ("readings" in result["suffix"]) != private
    for file, pin in result["files"].items():
        assert sha256((out / file).read_bytes()).hexdigest() == pin
    prior = History.load(out)
    assert list(prior.events) == pen.events
    assert decision_indices(prior) == [0, 2, 2]
    v = payload((out / "index.html").read_text())
    assert v["where"] == [0, 2, 2]
    assert (v["cells"] is None) == private
    assert v["origins"][2]["position"] == 1
    for tile, original in zip(v["new"], prior.visual.cells, strict=True):
        ink = Image.open(BytesIO(b64decode(v["bank"][tile]["src"])))
        assert ink.tobytes() == original.rgba and ink.mode == "RGBA"
    assert v["new"][1:] == v["page"]
    out2 = tmp_path / "new"
    r = run(out2, "--history", str(out), "--through", "1", "--edit", "0=C")
    assert r["prior"]["events"] == 1
    assert len(History.load(out2).visual) == 4
    assert prior.visual.cells[0] != History.load(out2).visual.cells[0]
    with pytest.raises(ValueError):
        run(out)
    with pytest.raises(ValueError):
        run(tmp_path / "bad", "--through", "1")


def test_json_escaped_and_no_extra_cell():
    obj = Continuation(Stub()).write("AB", maximum=9)
    label = "a</script><br>"
    summary = dict(
        stop="eos",
        writer="shared",
        weights="marker",
        parameters=1,
        suffix=dict(readings=dict(cells=[None, label, "B"])),
    )
    body = inspect_ink(obj, History(), summary).decode()
    assert label not in body and payload(body)["cells"][1] == label
    assert decision_indices(SimpleNamespace(events=["field", "lookup"], visual=[])) == []
