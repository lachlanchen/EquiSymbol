"""Original-picture transport and two independently abstaining decisions."""

from hashlib import sha256
from zipfile import ZipFile
import json
import numpy as np
import pytest
from PIL import Image
import torch

from radial import stream_sign_volume as volume
from radial.stream_sign_index import PictureIndex
from radial.stream_folio import Glyph, Folio, png
from radial.stream_ink_sheet import unpack
from radial.stream_example_bank import one
from radial.match_drawing import display, source


def mark(i=1):
    x = np.full((67, 29, 4), 255, np.uint8)
    x[7:60, 12:18, :3] = 0
    x[26:32, 2:26, :3] = 0
    x[2:10, 6:14, :] = [14, 28, 60, i]
    return Image.fromarray(x)


class Sight:
    def see(self, x):
        assert x.shape == (48, 48)
        z = torch.zeros(1, 128)
        z[0, 3] = 1
        return z, torch.tensor([[40.0, -13.0, -10.0, -6.0]])


def reader(image, letter, table=True):
    keys = np.eye(128)[[0, 1, 2, 3, 4]]
    images = [png(mark(16 * i)) for i in range(5)]
    return volume.Volume(
        Sight(),
        PictureIndex(keys, [2, 2, 1]),
        keys[::-1] if table else None,
        tuple("日月空海風") if table else (),
        images.__getitem__,
        dict(image=image, letter=letter),
    )


@pytest.mark.parametrize("image,letter", [(None, None), (0, None), (None, 0), (0, 0)])
def test_votes_do_not_overwrite_query(image, letter):
    src = Glyph.from_image(mark(), text="假")
    draft = reader(image, letter).read(src)
    assert draft.source == src.anonymous()
    assert draft.example == Glyph.from_image(mark(48))
    assert draft.report()["name"] == ("月" if letter == 0 else None)
    assert draft.answer == (draft.example if image == 0 else draft.source)
    assert draft.ordinal == 3 and draft.image.indices[0] == 1
    f = display(draft)
    assert source(f["input.html"]).cells[0] == draft.source
    assert one(f["answer.png"]) == draft.answer
    assert draft.pair == unpack(f["comparison.html"])
    assert reader(image, letter, False).read(mark()).answer == draft.answer


def test_unreadable_and_bad_fields():
    r = reader(0, 0)
    for val in ("white", "black", (3, 4, 5, 0)):
        s = Image.new("RGBA", (31, 12), val)
        reply = r.read(s)
        assert reply.answer == Glyph.from_image(s) and reply.report()["status"] == "empty"
        assert reply.report()["name"] is None and not reply.image.accepted
        assert "example.png" not in display(reply)
    with pytest.raises(ValueError):
        reader(0, float("nan"))
    with pytest.raises(ValueError):
        r.read(Folio((Glyph.from_image(mark()),) * 2))


def test_cpu_carrier_exact():
    from radial.stream_selection_base import lexicon

    joint = lexicon()[1]
    r = reader(0, 0)
    s = r.read(mark())
    files = display(s, joint)
    assert r.read(files["input.eqg"], joint=joint).report() == s.report()
    assert one(files["answer.eqg"], joint) == s.example
    assert source(files["input.html"]).cells[0] == s.source


def test_picture_mode_needs_no_spelling_or_classifier(tmp_path, monkeypatch):
    # The empty test omits names, classes and classifier files entirely.
    rels = {"index": "np", "archive": str(volume.BOOK), "eye": "eye"}

    def p(k):
        return tmp_path / rels[k]

    images = [png(mark(16 * i)) for i in range(5)]
    p("archive").parent.mkdir(parents=True)
    with ZipFile(p("archive"), "w") as z:
        for i, b in enumerate(images):
            z.writestr(f"{i}.png", b)
    p("eye").write_bytes(b"mock")
    monkeypatch.setattr(volume, "load_eye", lambda *a: Sight())
    with p("index").open("wb") as f:
        np.savez(
            f,
            features=np.eye(128)[[0, 1, 2, 3, 4]],
            sizes=[2, 2, 1],
            ordinal=np.arange(5),
            source=np.array([sha256(b).digest() for b in images], dtype="V32"),
        )
    spec = {
        "schema": 1,
        "selection": "native-1",
        "cuts": {"image": 0.0, "letter": 0.0},
        "categories": 3,
        "files": {k: {"file": v, "sha256": volume.file_hash(p(k))} for k, v in rels.items()},
    }
    install = tmp_path / volume.INSTALL
    install.parent.mkdir(parents=True)
    install.write_text(json.dumps(spec))
    pin = volume.file_hash(install)
    with volume.Volume.load(pin, root=tmp_path, pictures_only=True) as stream:
        got = stream.read(mark())
        assert got.answer == one(images[3])
        assert got.report()["name"] is None and not got.candidates
    assert stream.archive.fp is None
    with pytest.raises(ValueError):
        volume.Volume.load(pin, root=tmp_path)
    with p("index").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError):
        volume.Volume.load(pin, root=tmp_path, pictures_only=True)


def test_independent_cpu_rows_rejoin_only_after_serial_reentry(tmp_path, monkeypatch):
    from research import replay_stream_oracle as p
    from radial.stream_selection_base import lexicon
    from radial.stream_sign_index import raster

    joint = lexicon()[1]
    v = reader(0, None)
    v.spec = dict(mode="literal", selection="native-1")
    a = dict(
        classes=np.array([1, 0, 2]),
        sizes=np.array([2, 2, 1]),
        source=np.array([sha256(v.get(i)).digest() for i in range(5)], dtype="V32"),
    )
    query = [png(mark(k)) for k in (2, 10)]
    names = [f"HUST-OBC/{k}.png" for k in range(len(query))]
    path = tmp_path / "collection.zip"
    with ZipFile(path, "w") as z:
        for n, b in zip(names, query, strict=True):
            z.writestr(n, b)
    docs = [
        dict(
            index=j,
            path=n,
            category=j,
            sha256=sha256(b).hexdigest(),
            eligible=True,
            literal="月",
            training=1,
        )
        for j, (n, b) in enumerate(zip(names, query, strict=True))
    ]
    monkeypatch.setattr(p, "BOOK", path)
    monkeypatch.setattr(p.work, "LOCAL", tmp_path)
    monkeypatch.setattr(p.panel, "assets", lambda m, s: [raster(one(b)) for b in query])
    monkeypatch.setattr(p.data, "records", lambda *a: docs)
    monkeypatch.setattr(p, "specimen", lambda *x: x[-1])
    r = v.read(query[0])
    view = dict(
        five_rank=[r.image.indices] * 2,
        literal_rank=[r.letter.indices] * 2,
        five_confidence=[r.image.probability] * 2,
        literal_confidence=[r.letter.probability] * 2,
        five_support=np.full(2, r.ordinal),
        five_sha256=[a["source"][r.ordinal]] * 2,
    )
    for name, sign in (("test", True), ("unassigned", False)):
        if not sign:
            view["literal_rank"] = np.zeros((2, 5), np.int32)
        np.savez(tmp_path / p.panel.bookname(name, "native-1"), **view)
        out = p.compare(tmp_path, v, joint, "unused", a, name, {})
        assert out["qualifies"] == sign
        if sign:
            assert out["grades"]["named"] == 2 and out["grades"]["right_image"] == 1
            assert out["examples"] == [["right", "accepted"], ["wrong"]]
        else:
            assert out["grades"] == {} and out["examples"] == [["first_unassigned"]]
