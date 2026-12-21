from pathlib import Path
import pytest
import json
from equisymbol import illustrated_room as web, read_illustrated as cli
from equisymbol.visual_dialogue import illustrated_reading as r, ink
from radial.stream_folio import png
from types import SimpleNamespace
from test_local_illustrations_runtime import point

pytest_plugins = ["test_local_illustrations_runtime"]


def test_paths_and_streams(engines, tmp_path):
    book, caption, direction = engines
    ptr = SimpleNamespace(network=None, read=lambda im: point("水"))
    optic = r.OpticalInput()
    actor = r.Reader(optic, ptr, caption, book, "commons", "local", direction=direction)
    args = ["--text", "水", "--out", str(tmp_path / "request")]
    record = cli.invoke(actor, cli.arguments(args))
    assert record["stop"] == "stop" and not record["language_model"]
    assert Path(record["glyphs"]).exists()
    a = json.loads(Path(record["evidence"]).read_bytes())
    assert "fixation.eqg" in a["files"]
    image = tmp_path / "q.png"
    image.write_bytes(png(ink.snapshot("水")))
    actual = cli.invoke(
        actor, cli.arguments(["--image", str(image), "--out", str(tmp_path / "photo")])
    )
    assert Path(actual["glyphs"]).read_bytes() == Path(record["glyphs"]).read_bytes()
    with pytest.raises(SystemExit):
        cli.arguments(args)


def test_shell_and_restrictions():
    cli.arguments(["--serve", "--port", "9200"])
    shell = web.shell("local", "commons")
    assert b'data-route="local"' in shell and b'data-edition="commons"' in shell
    assert b"Qwen3-VL-8B" not in shell and b"/library.js" in shell
    with pytest.raises(ValueError):
        web.shell("anything", "commons")
    for args in [
        [],
        ["--folder", "test", "--serve"],
        ["--text", "x", "--serve"],
        ["--port", "0", "--serve"],
        ["--serve", "--device", "0"],
    ]:
        with pytest.raises(SystemExit):
            cli.arguments(args)
    fake = SimpleNamespace(edition=SimpleNamespace(policy="local"))
    with pytest.raises(ValueError):
        web.Room.dispatch(fake, "", dict(op="ask"), None)
