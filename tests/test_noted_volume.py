"""Page-only caches must survive reuse, reject mixing and return the source."""

from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace as S
import base64
from hashlib import sha256
import json

from PIL import Image
import pytest
import torch
from radial.ilm.tokens import lexicon
from equisymbol import noted_volume as n
from equisymbol.visual_dialogue import reading

v = n.book


def test_capacity_and_schedule():
    jobs = list(enumerate([S(length=x) for x in [1, 2, 512] * 15]))
    batches = list(n.batches(jobs))
    assert sorted(k for x in batches for k, _ in x) == list(range(len(jobs)))
    assert all(
        len(x) <= 8 and len(x) * (max(r.length for _, r in x) + 128) <= 4096
        for x in batches
    )


def test_cache_identity(tmp_path):
    row = n.Note(b"fixture", "digest", 2, "cap", 48)
    a = {"name": "first", "keys": [1, 2]}
    path = tmp_path / "one"
    n.save(path, a, [row])
    assert n.recover(path, a, 1)[0].spec() == row.spec()
    with pytest.raises(ValueError, match="another"):
        n.recover(path, {"name": "second"}, 1)
    with pytest.raises(ValueError, match="Incomplete"):
        n.recover(path, a, 2)
    with pytest.raises(FileExistsError):
        n.save(path, a, [row])
    with pytest.raises(ValueError, match="changed"):
        n.recover(path, a, 1)[0].read()
    assert (path / "data.json").stat().st_size < 1024


@pytest.mark.skipif(
    not Path(".local/multimodal/base/tokenizer.json").exists(),
    reason="needs local spelling alphabet",
)
def test_restored_reader(tmp_path, monkeypatch):
    def note(x):
        d = n.Carrier.make(lexicon(), reading.take(x).glyphs)
        assert len(d.ink) == len(x)
        return n.Note(d.payload, sha256(d.payload).hexdigest(), len(d.ink), "close", 1)

    words = ["aaaaabbbbbcccccc", "uuuuuvvvvvwwwwww", "新书旧字形"]
    marks = [note(x) for x in words]
    calls = []

    def copies(base, pairs, limit):
        calls.append((limit, len(pairs)))
        return {
            i: marks[1] if limit == n.g.QUESTION_LIMIT else marks[i] for i, _ in pairs
        }

    path = tmp_path / "book"
    path.mkdir()
    for i in range(3):
        Image.new("RGB", (68, 48), (55 + i, 55 + i, 55 + i)).save(path / f"{i}.png")

    def hidden(base, x, k):
        tensor = torch.zeros(3, 4096)
        tensor[:, 17] = 1
        return tensor, (1, 3)

    monkeypatch.setattr(n, "copies", copies)
    monkeypatch.setattr(v, "_hidden", hidden)
    monkeypatch.setattr(n.prompt.Plane, "prepare", lambda *a: None)
    app = S(
        about=dict(revision="x", source="fixture"),
        _gate=S(
            turn=nullcontext,
            base=S(
                net=S(device="cpu", dtype=torch.float32),
                proc=None,
                compose=lambda x: S(
                    picture=lambda: Image.new("RGB", (128, 48), "white")
                ),
            ),
        ),
    )
    leaves = v.Folder(path)
    root = tmp_path / "cache"
    simple = n.Reader(app, leaves, index=root, with_notes=False)
    a, _ = simple.select("v")
    assert not calls and a["selected"] == 1 and a["tie"] and a["method"] == "centered"
    r = n.Reader(app, leaves, index=root)
    b, files = r.select("v")
    assert b["selected"] == 2 and b["calibrated"] == 1 and b["order"][0] == 2
    assert files["source.png"] == v.png(leaves.read(1)) and b["notes"]["margin"] > 0
    assert base64.b64decode(b["notes"]["question_packet"]) == marks[1].packet
    assert base64.b64decode(b["notes"]["matches_png"]).startswith(b"\x89PNG")
    assert calls == [(n.g.PAGE_LIMIT, 3), (n.g.QUESTION_LIMIT, 1)]
    assert len(b["matches"]) == 3
    json.dumps(b)
    restored = n.Reader(app, leaves, index=root)
    c, again = restored.select("v")
    assert c["supplemental"]["restored"] == 3 and len(calls) == 3
    assert c["notes"] == b["notes"] and files == again
    Image.new("RGB", (64, 48)).save(path / "1.png")
    with pytest.raises(ValueError, match="changed"):
        restored.select("v")
    f = restored.notes[2].packet
    f.write_bytes(marks[1].packet)
    with pytest.raises(ValueError, match="changed"):
        n.Reader(app, leaves, index=root)
