"""Exercise export mechanics without loading predictor weights."""

import json
from threading import RLock
from types import SimpleNamespace as Data

import numpy as np
import pytest
from PIL import Image
from equisymbol import across, article, paper_reader, sweep_attention as law
from equisymbol import continuous_page as cp
from equisymbol.volume_command import arguments
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier


def returned(*, learned=False, photo=False):
    base = article.capture("ink")
    first = base
    if photo:
        original = Image.new("RGB", (35, 19), (234, 227, 180))
        original.putpixel((3, 4), (21, 12, 230))
        cuts = np.array(
            [[j * 11, 0, j * 11 + 10, 19, j, int(j == 1)] for j in range(3)]
        )
        first = article.Reading(base.visual, original, cuts)
    second = article.capture("yes")
    last = article.capture("画字")
    reader = Data(body=Data(words=[last.visual] * 8, lock=RLock()))
    v = cp.Volume(reader, [first, None, second, last], {1: "blank"})
    pages = [paper_reader.Address(k, page=p) for k, p in enumerate([2, 3, 2, 6])]
    b = across.Book(
        v, pages, dict(channel="pdf", sheets=[dict(page=p) for p in [2, 3, 6]])
    )
    q = cp.Inquiry(v, article.capture("<?x>"), None)
    for k, f in enumerate(v.pages):
        q.readings[k] = law.Sheet(
            len(f.visual),
            1,
            0,
            len(f.visual),
            -1.0 - k,
            0.0,
            (1.0 if learned else -10.0,) + (-12.0,) * 7,
        )
    return across.Inspection(b, q)


def test_removing_all_regions_preserves_source_addresses(tmp_path):
    r = returned()
    assert r.full.field == 0 and r.test_page == 2
    assert r.without(2).field == 3
    assert r.without(6).field == 0
    for bad in [0, 3, 8, 2.0, True]:
        with pytest.raises(ValueError):
            r.without(bad)
    out = r.pack()
    assert out.record["no_readings"] == [3]
    assert out.record["after"]["location"]["unit"] == 6
    assert out.record["full"]["answer"]["text"] == "ink"
    assert out.record["after"]["answer"]["text"] == "画字"
    assert b"<?x>" not in out.files["index.html"]
    assert b"&lt;?x&gt;" in out.files["index.html"]
    path = tmp_path / "evidence"
    out.save(path)
    assert across.source(path / "answer.eqg") == r.answer.source
    assert json.loads((path / "reading.json").read_text())["removed"] == 2
    with pytest.raises(FileExistsError):
        out.save(path)


def test_no_implied_evidence_for_a_learned_answer():
    r = returned(learned=True)
    out = r.pack()
    assert out.record["full"]["location"] == {"kind": "inventory", "word": 0}
    assert "context.png" not in out.files
    assert b"no source location" in out.files["index.html"]


def test_original_marks_are_separate_from_machine_reading():
    r = returned(photo=True)
    d = r.pack()
    assert d.record["full"]["inserted"] == [1] and "highlight.png" in d.files
    assert len(d.record["full"]["context"]["boxes"]) == 3
    first = Carrier.receive(lexicon(), d.files["answer.eqg"])
    assert first.ink == r.answer.source
    assert d.files["answer.eqg"] != d.files["proposal.eqg"]
    assert d.record["full"]["proposal"]["text"] == "ink"


def test_single_page_and_empty_evidence():
    reader = Data(body=Data(lock=RLock()))
    x = article.capture("abc")
    v = cp.Volume(reader, [x], {})
    q = cp.Inquiry(v, x, None)
    q.readings[0] = law.Sheet(3, 1, 1, 3, -1.0, 0.0, (-12.0,) * 8)
    b = across.Book(
        v, [paper_reader.Address(17, 2048)], dict(channel="text", sheets=[])
    )
    r = across.Inspection(b, q)
    packet = r.pack()
    assert r.without(18) is None
    assert packet.record["full"]["location"]["offset"] == 2049
    assert packet.record["after"] is None
    assert not any(name.startswith("after-") for name in packet.files)


def test_files_and_argument_contract(tmp_path):
    p = tmp_path / "bad.json"
    for obj in (True, {"fake": 1}, [False], ["x"], [2.5], []):
        p.write_text(json.dumps(obj))
        with pytest.raises(ValueError):
            across.source(p)
    with pytest.raises(SystemExit):
        arguments(["--page", "a", "--ask", "x", "--out", str(tmp_path)])
    a = arguments(
        ["--page", "a", "--page", "b", "--ask", "x", "--out", str(tmp_path / "new")]
    )
    assert len(a.page) == 2


def test_actual_pdf_page_removal():
    from io import BytesIO
    from research.without_page.delivery import shorten
    from equisymbol.document_eye import library

    a, b, c = (Image.new("RGB", (127, 129), name) for name in ("blue", "green", "red"))
    data = BytesIO()
    a.save(data, "PDF", save_all=True, append_images=[b, c])
    shortened = shorten(data.getvalue(), 2)
    with library.pdf(shortened) as doc:
        assert len(doc) == 2
