"""Round-trip the native cell stream without a hidden text channel."""

import json
from types import SimpleNamespace

import pytest
from equisymbol import field as f
from .test_field_system import shape


def test_identity_without_text_for_unknown_cells(tmp_path):
    a = f.Pages()
    image = f.Folio(tuple(shape("错") for _ in range(299)))
    record = a.add("anon", image)
    a.commit(tmp_path / "page", dict(observed=record))
    paths = [str(tmp_path / "page" / k) for k in record["frames"]]
    assert len(paths) == 2
    restored = f.view(("frames", json.dumps(paths)))
    assert restored == image.strip_labels()
    assert f.Folio.read(open(paths[0], "rb").read()) == f.Folio(image.cells[:256]).strip_labels()
    with pytest.raises(FileExistsError):
        a.commit(tmp_path / "page", {})


def test_walsh_stream_requires_every_spelling(tmp_path):
    a = f.Pages()
    empty = a.tokens("blank", f.Lens(tuple()), True)
    assert empty["tokens"] is None and not a.files
    g = f.Folio((shape(),))
    x = f.spelling(dict(visual=g, text=f.UNKNOWN, unknown=[0]))
    assert a.tokens("opaque", x, True)["text"] is None and not a.files
    text = "河流 abc"
    y = a.tokens("plain", f.Lens(tuple(text)), True)
    packet = a.files["plain.walsh"]
    assert y["text"] == text and f.codes.decode(packet).ids == y["tokens"]
    path = tmp_path / "cool"
    path.write_bytes(packet)
    assert f.view(("walsh", str(path))) == f.view(("tokens", json.dumps(y["tokens"])))


def test_questions_reuse_one_input_and_keep_original(tmp_path):
    q = f.Folio((shape().anonymous(),))
    answers = []

    class Source:
        camera = "marks"
        logit = None
        native = SimpleNamespace(field=SimpleNamespace(region=lambda *args: None))

        def __len__(self):
            return 1

        def slice(self, start, end, original=False):
            return q

        def ask(self, x):
            answers.append(x)
            return dict(
                status="ok",
                stop="interval",
                text=None,
                unknown=[0],
                original=q,
                visual=q,
                start=0,
                end=1,
            )

    seen = []

    def view(page):
        seen.append(page)
        return Source()

    reader = SimpleNamespace(open=view, inventory=lambda: dict(parameters=3))
    args = f.parser().parse_args(
        [
            "read",
            "--manifest",
            "model",
            "--sha256",
            "abcd",
            "--source",
            "source",
            "--question",
            "q",
            "--question",
            "q2",
            "--codes",
            "--output",
            str(tmp_path / "reading"),
        ]
    )
    f.validate(args)
    f.execute(args, reader)
    assert seen == ["source"] and answers == ["q", "q2"]
    out = json.loads((args.output / "result.json").read_text())
    assert out["answers"][0]["spelling"]["holes"] == [0]
    assert not any(k.endswith(".walsh") for k in out["files"])
    assert f.Folio.read((args.output / "reply-001-0000.png").read_bytes()) == q
