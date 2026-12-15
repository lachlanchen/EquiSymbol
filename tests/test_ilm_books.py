from hashlib import sha256
import json
import pytest

from equisymbol.consult import parser, run, record
from equisymbol.library import collection, library
from radial.ilm.workbench import ILM
from radial.stream_folio import Folio, Glyph
from radial.stream_ink_sheet import sheet, unpack
from radial.stream_scroll import Address
from radial.ilm.language import Lens, Reply


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf8")
    return path


def test_opaque_lookup_through_installed_pointer(tmp_path):
    title = Folio((Glyph(2, 1, bytes([0, 0, 0, 255, 250, 250, 250, 255])),))
    (tmp_path / "a.html").write_bytes(sheet(title))
    q = {"stream": "a.html"}
    bank = write(tmp_path / "index.json", [{"title": q, "page": [q, " 7"]}])
    item = write(tmp_path / "q.json", [q])
    options = parser().parse_args(
        [
            "--input",
            str(item),
            "--collection",
            str(bank),
            "--output",
            str(tmp_path / "result"),
            "--locate-only",
        ]
    )
    report = run(options)
    assert report["status"] == "located" and report["answer"] is None
    assert report == json.loads((options.output / "result.json").read_bytes())
    for name, h in report["files"].items():
        assert sha256((options.output / name).read_bytes()).hexdigest() == h
    for x in ("title", "question"):
        assert unpack((options.output / f"{x}.html").read_bytes()) == title
    saved = unpack((options.output / "page.html").read_bytes())
    assert saved.cells[0] == title.cells[0] and len(saved) == 3
    a, err = Address.receive((options.output / "address.bin").read_bytes())
    assert not any(err) and a.cells(title) == title
    with pytest.raises(FileExistsError):
        run(options)
    options.output = tmp_path / "absent"
    write(item, ["x"])
    result = run(options)
    assert result["status"] == "absent" and result["page"] is None
    assert set(result["files"]) == {"question.html", "title.html", "address.bin"}


def test_lookup_by_text_or_bytes_and_public_cli_guard(tmp_path):
    book = write(tmp_path / "dict.json", [dict(title="木", page="tree")])
    p = library(book)
    visual = p.model.stream("木").visual
    for q in (visual, "木", p.model.stream(visual).blind()):
        v = p.visit(q)
        assert v.reference.title == visual
        assert v.entry.page == p.model.stream("tree").visual
    with pytest.raises(ValueError):
        library(book, model=ILM(), folder=tmp_path)
    opts = parser().parse_args(
        ["--question", "木", "--collection", str(book), "--output", str(tmp_path / "one")]
    )
    with pytest.raises(ValueError, match="writer"):
        run(opts)
    assert not opts.output.exists()
    write(book, [dict(title={"bytes": ["5pyo"]}, page="tree")])
    assert collection(book)(visual) == v.entry
    write(book, [dict(title="A", page="1"), dict(title="A", page="2")])
    with pytest.raises(ValueError, match="different"):
        collection(book)


def test_book_records_confine_files(tmp_path):
    folder = tmp_path / "media"
    folder.mkdir()
    outer = tmp_path / "secret.txt"
    outer.write_text("test")
    (folder / "outside").symlink_to(outer)
    for item in (
        [dict(title="x", page={"file": "outside"})],
        [dict(title="X", page={"file": "../secret.txt"})],
        [dict(title="x", page="5", answer="X")],
        [dict(title="x" * 97, page="one")],
        [],
        {},
    ):
        with pytest.raises(ValueError):
            collection(write(folder / "data.json", item))


def test_record_verifies_by_lift_offset(tmp_path):
    pipe = library(write(tmp_path / "b.json", [dict(title="a", page="abc")]))
    v = pipe.visit("a")
    gap = pipe.model.stream("\n\n").visual

    def lifted(j):
        return Reply(
            v.entry.page.take((0,)),
            Lens((None,)),
            "end",
            (dict(action="lift", field="question", position=j),),
            trace={},
        )

    data, parts = record(v, lifted(0), gap=gap, pictures_only=True)
    assert "reading" not in data["answer"] and "projection" not in data["answer"]
    assert Folio.read(parts["answer.png"]) == unpack(parts["answer.html"])
    assert v.prompt(gap) == unpack(parts["input.html"])
    with pytest.raises(ValueError, match="ink differs"):
        record(v, lifted(1), gap=gap)
