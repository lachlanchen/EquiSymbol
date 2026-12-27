"""No GPU required for browser combinations, admission or shared ownership."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace
from shutil import which
from subprocess import run

import pytest

from equisymbol import serve, compiled_ink, writing_table, glyph_table


def test_all_install_combinations():
    sources = [p[1:] for p in Path("ilm-serve-files.txt").read_text().splitlines()]
    assert sources == sorted(set(sources))
    assert all(
        Path(p).is_file() and ".." not in Path(p).parts and not p.startswith(("/", "."))
        for p in sources
    )
    for name in (
        "together",
        "marks",
        "volume",
        "classroom",
        "lessons",
        "table",
        "language",
    ):
        content = Path(f"ilm-{name}-files.txt").read_text()
        assert all(row[1:] in sources for row in content.splitlines())
    for book, course, writing in product((False, True), repeat=3):
        js = serve.table.script(book)
        if writing:
            js = writing_table.controls(js)
        js = serve.read_together.script(glyph_table.script(js))
        if course:
            js = serve.lesson_room.interface(js)
        assert js.count(b"function spanControls(") == 1
        assert js.count(b'lesson.value = "local"') == int(course)
        if which("node"):
            run(["node", "--check"], input=js, check=True)


def test_operations_across_course_types(tmp_path):
    assert serve.options([]).columns == "off"
    args = serve.options(
        [
            "--book",
            str(tmp_path),
            "--index",
            str(tmp_path / "ix"),
            "--shelf",
            "--lessons",
            "here",
            "--pin",
            "b" * 64,
            "--alphabet",
            "page",
            "--compiled",
            "--layout",
            "--auto",
        ]
    )
    assert args.shelf and args.layout and args.auto and args.lessons == Path("here")
    assert args.columns == "auto" and args.book == tmp_path
    for bad in (
        ["--port", "65536"],
        ["--index", "x"],
        ["--pin", "b" * 64],
        ["--book", str(tmp_path / "gone.pdf")],
        ["--device", "cpu", "--lessons", "here"],
        ["--device", "cpu", "--compiled"],
        ["--lessons", "here", "--pin", "X" * 64],
    ):
        with pytest.raises(SystemExit):
            serve.options(bad)


def test_course_and_compiler_share_an_owner(monkeypatch):
    opens = []

    def stub(app):
        opens.append(app)
        return SimpleNamespace(app=app, pins={"ink": "one"})

    def compile(desk):
        return SimpleNamespace(
            app=desk.app, pins=desk.pins, compiled_arms=("original", "ink")
        )

    monkeypatch.setattr(serve.table.desk, "Writers", stub)
    monkeypatch.setattr(compiled_ink, "Compiled", compile)
    for course, compiled in product((False, True), repeat=2):
        app = object()
        edition = serve.lesson_room.Edition(Path("."), "a" * 64, "b" * 64, 8)
        desk = serve.assemble(app, edition if course else None, compiled)
        assert opens == [app] and desk.app is app
        assert ("local" in desk.pins) == course
        active = getattr(desk, "compiled_arms", ())
        assert ("original" in active) == compiled and ("local" in active) == course
        if course:
            assert desk.base.app is app and desk.core._writers is desk.base
            desk.core.close()
        opens.clear()


def test_room_extends_the_existing_readers():
    order = serve.Room.mro()
    assert order[1:4] == [
        serve.read_together.Room,
        serve.lesson_room.Room,
        glyph_table.Room,
    ]
