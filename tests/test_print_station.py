import importlib.util
from pathlib import Path
import subprocess
import pytest

from equisymbol import print_station as kit

spec = importlib.util.spec_from_file_location("launch", kit.ROOT / "tools/station.py")
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)


def test_independent_folder_uses_same_models(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    out = tmp_path / "private"
    out.mkdir()
    items = {}
    for name, kind in (
        ("station.py", "program"),
        ("models/one", "asset"),
        ("notice", "notice"),
    ):
        p = root / name
        p.parent.mkdir(exist_ok=True)
        p.write_text("test asset")
        items[name] = dict(
            src=name, kind=kind, bytes=p.stat().st_size, sha256=kit.digest(p)
        )
    data = dict(format=launch.FORMAT, files=items)
    key = kit.place(root, out, data)
    assert (root / "models/one").samefile(out / "models/one")
    assert not (root / "station.py").samefile(out / "station.py")
    assert launch.verify(out, key) == data
    with pytest.raises(ValueError):
        launch.verify(out, "0" * 64)
    (out / "notice").write_text("other data")
    assert (root / "notice").read_text() == "test asset"
    with pytest.raises(ValueError):
        launch.verify(out)
    (out / "notice").write_text("test asset")
    (out / "models/one").unlink()
    with pytest.raises(ValueError):
        launch.verify(out)
    (out / "models/one").symlink_to(root / "models/one")
    with pytest.raises(ValueError):
        launch.verify(out)


def test_static_local_imports_and_ignored_material(tmp_path):
    keep = [
        "radial/__init__.py",
        "radial/feature.py",
        "equisymbol/part/lookup.py",
        "radial/parser.py",
        "radial/run.py",
        "radial/other.py",
        "equisymbol/part/key.py",
    ]
    for k in [*keep, "radial/secret.txt", "radial/unused.py"]:
        dest = tmp_path / k
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.touch()
    (tmp_path / "radial/feature.py").write_text("from . import other\nimport math\n")
    (tmp_path / "radial/run.py").write_text(
        "from .parser import app\ndef show():\n  from equisymbol.part import lookup\n"
    )
    (tmp_path / "radial/parser.py").write_text("import radial.feature\n")
    (tmp_path / "equisymbol/part/lookup.py").write_text("from .key import go\n")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    assert kit.programs(tmp_path, ("radial.run",)) == sorted(keep)


def test_names_stay_local(tmp_path):
    assert kit.local("models/one") == Path("models/one")
    for name in ("", "a//b", "x/../../../y", "//tmp/a", "./file", ".."):
        with pytest.raises(ValueError):
            kit.local(name)
    with pytest.raises(FileExistsError):
        kit.install(tmp_path)


def test_user_only_extensions_have_no_startup_files_or_external_links(tmp_path):
    with pytest.raises(ValueError):
        kit.wheel_members("../something")
    assets = {}
    for pkg in kit.needed():
        for name, (src, key) in kit.wheel_members(pkg).items():
            assert not name.endswith((".pth", ".pyc"))
            assets["packages/" + name] = dict(
                src=name,
                package=pkg,
                bytes=src.stat().st_size,
                sha256=key,
                kind="extension",
            )
    folder = tmp_path / "installation"
    folder.mkdir()
    kit.place(tmp_path, folder, dict(files=assets))
    for name, item in assets.items():
        f = folder / name
        assert f.resolve() == f and kit.digest(f) == item["sha256"]
