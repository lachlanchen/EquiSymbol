import json
from io import BytesIO
from types import SimpleNamespace
from PIL import Image
import pytest
from equisymbol import page_view as pv, view_cli as cli


def test_questions_keep_file_bases_and_gaps(tmp_path, capsys):
    inp = b'{"page_file":"one","ask":"alpha"}\n{"ask_file":"a","page":"b","page":"c"}\nnull\n{"page_file":"two","ask":"beta"}\n'

    def read(core, args, out):
        assert args.page is None
        return dict(path=str(args.page_file), question=args.ask, leaf=out.name)

    folder = tmp_path / "new"
    assert cli.batch(None, folder, BytesIO(inp), tmp_path, read) == 2
    lines = [json.loads(row) for row in capsys.readouterr().out.splitlines()]
    assert [r["row"] for r in lines] == [1, 2, 3, 4]
    assert [r.get("question") for r in lines] == ["alpha", None, None, "beta"]
    assert lines[3]["path"] == str(tmp_path / "two") and lines[3]["leaf"] == "000004"
    with pytest.raises(FileExistsError):
        cli.batch(None, folder, BytesIO(inp), tmp_path, read)


def test_long_and_bad_utf8(tmp_path):
    raw = b"x" * (cli.LIMIT * 2 + 1) + b'\n\xfe\n{"page":"yes","ask":"no"}'
    a, b, c = list(cli.entries(BytesIO(raw), tmp_path))
    assert a == (0, None) and b == (1, None) and c[1].ask == "no"


def test_errors_propagate(tmp_path):
    def broken(*_):
        raise RuntimeError("failed")

    with pytest.raises(RuntimeError):
        cli.batch(
            None,
            tmp_path / "batch",
            BytesIO(b'{"page":"a","ask":"b"}'),
            tmp_path,
            broken,
        )


def test_replay_handles_frames(monkeypatch):
    rgb = Image.new("RGB", (40, 42))
    monkeypatch.setattr(pv.replay, "png", lambda x: rgb.copy())
    original = pv.field(b"plain")
    assert original.source.info[pv._SCREEN]
    rgb.paste(Image.fromarray(pv.sw.TAG).convert("RGB"), (0, 0))
    seen = []
    monkeypatch.setattr(pv.sw, "observe", lambda pic: seen.append(pic))
    pv.field(b"framed")
    assert seen[0].tobytes() == rgb.tobytes() and pv._SCREEN not in seen[0].info


def test_opaque_keeps_pixels_and_order(monkeypatch):
    log = []

    def native(q, p):
        log.append((q.source.getpixel((1, 2)), p.source.getpixel((7, 1))))
        return pv.sw.Reply("native", "rejected", None)

    def png(red):
        b = BytesIO()
        Image.new("RGB", (23, 24), (red, 1, 18)).save(b, format="PNG")
        return b.getvalue()

    viewer = pv.Viewer(SimpleNamespace(_native=native))
    for i in (14, 201, 18):
        assert viewer.ask(png(i), png(101)).decision == "replay"
    assert log == [((i, 1, 18), (101, 1, 18)) for i in (14, 201, 18)]


def test_flags(tmp_path):
    p = cli.parser()
    for args in (
        ["--serve", "--out", "a"],
        ["--page", "text"],
        ["--batch", "-", "--ask", "x", "--out", "there"],
        ["--out", str(tmp_path), "--page", "text", "--ask", "more"],
    ):
        with pytest.raises(ValueError):
            cli.validate(p.parse_args(args))
    cli.validate(p.parse_args(["--serve"]))
    cli.validate(
        p.parse_args(["--ask", "x", "--page", "b", "--out", str(tmp_path / "new")])
    )


def test_automatic_is_explicit_and_only_photographic():
    from equisymbol.page_auto import Auto

    p = cli.parser()
    assert not p.parse_args(["--serve"]).auto
    assert p.parse_args(["--serve", "--auto"]).auto
    queries = []

    class General:
        def ask(self, q, p):
            queries.append(True)
            return pv.sw.Reply("general", "eos", None)

    class Selection:
        def measure(self, p):
            queries.append(p.size)
            return 1.0

    reader = Auto(Selection(), None, General())
    reader._native = lambda q, p: pv.sw.Reply("native", "complete", None)
    text = "Hello"
    for page in [text, pv.sw.printed(text).payload, pv.sw.printed(text).ink.framed()]:
        assert reader.ask("Who?", page).reply.engine == "native"
    assert not queries
    v = reader.ask("Who?", Image.new("L", (64, 32)))
    assert v.reply.engine == "general" and queries == [(64, 32), True]
