from hashlib import sha256
from pathlib import Path
import runpy
import sys

import pytest

T = Path(__file__).resolve().parents[1] / "tools"
APP = runpy.run_path(str(T / "ilm-open"))
ENTRIES = runpy.run_path(str(T / "ilm-menu"))


def test_verify_html(tmp_path):
    p = tmp_path / ".local/stream-v1/portable-lines/Lines.html"
    p.parent.mkdir(parents=True)
    sig = sha256(b"local").hexdigest()
    with pytest.raises(ValueError):
        APP["file_url"](tmp_path, sig)
    p.write_bytes(b"local")
    assert APP["file_url"](tmp_path, sig) == p.as_uri()
    p.write_bytes(b"other")
    with pytest.raises(ValueError):
        APP["file_url"](tmp_path, sig)


def test_entry_cleanup(tmp_path):
    import shutil

    if not shutil.which("desktop-file-validate"):
        pytest.skip("Desktop tools not installed")
    folder = tmp_path / "menu"
    folder.mkdir()
    root = tmp_path / "Real folder"
    (root / "tools").mkdir(parents=True)
    exe = root / "tools/ilm-open"
    exe.write_text('#!/bin/sh\n[ "$1" = --lines ] && [ "$2" = --url-only ]\n')
    exe.chmod(0o755)
    for sibling in ("ilm-daily", "ilm-link"):
        (exe.parent / sibling).hardlink_to(exe)
    install = ENTRIES["install"]
    install(folder, root, glyphs=True)
    shortcut = folder / "equisymbol-glyphs.desktop"
    assert f'Exec="{exe.parent}/ilm-link"' in shortcut.read_text()
    assert list(folder.iterdir()) == [shortcut]
    install(folder, root, remove=True, glyphs=True)
    install(folder, root, daily=True)
    assert list(folder.iterdir()) == [folder / "equisymbol-daily.desktop"]
    install(folder, root, remove=True, daily=True)
    with pytest.raises(ValueError):
        install(folder, root, daily=True, glyphs=True)
    install(folder, root)
    install(folder, root)
    assert len(list(folder.iterdir())) == 4
    f = folder / "equisymbol-lines.desktop"
    assert f'Exec="{exe}" --lines' in f.read_text()
    t = f.read_text()
    f.write_text("User override")
    with pytest.raises(FileExistsError):
        install(folder, root, True)
    assert f.read_text() == "User override" and len(list(folder.iterdir())) == 4
    f.write_text(t)
    install(folder, root, True)
    assert not list(folder.iterdir())
    with pytest.raises(ValueError):
        ENTRIES["make"](tmp_path / "Some%f", "desk")


@pytest.mark.parametrize(
    "native,cpu,flags",
    [
        (False, False, ["--all", "--compose"]),
        (False, True, ["--all", "--compose", "--cpu"]),
        (True, True, ["--study-only", "--cpu"]),
    ],
)
def test_profiles(native, cpu, flags, monkeypatch):
    log = []
    fn = APP["main"]
    monkeypatch.setitem(
        fn.__globals__, "foreground", lambda cmd, b: log.append((cmd[1:], b)) or 0
    )
    assert (
        fn(
            (["--native"] if native else [])
            + (["--cpu"] if cpu else [])
            + ["--url-only"]
        )
        == 0
    )
    assert log == [(flags, False)]


def test_wait_for_service(monkeypatch):
    log = []
    run = APP["foreground"]
    monkeypatch.setitem(run.__globals__, "show", lambda u, b: log.append((u, b)))
    monkeypatch.setitem(run.__globals__, "health", lambda: log.append("live"))

    def cmd(output, status):
        return [
            sys.executable,
            "-c",
            f"import time; print({output!r},flush=True); time.sleep(.15); raise SystemExit({status})",
        ]

    assert run(cmd("Already open", 5), True) == 5 and log == []
    assert (
        run(cmd("Printed papers available at " + APP["URL"] + "papers", 0), True) == 1
        and log == []
    )
    assert run(cmd(APP["READY"] + "\n" + APP["READY"], 0), False) == 0
    assert log == ["live", (APP["URL"], False)]


def test_stop_on_interrupt(tmp_path, monkeypatch):
    run = APP["foreground"]

    def interrupt(*_):
        raise KeyboardInterrupt()

    saved = tmp_path / "exit"
    monkeypatch.setitem(run.__globals__, "health", interrupt)
    script = f"""import signal,time
signal.signal(signal.SIGINT, lambda *_: exit(0))
try:
    print({APP["READY"]!r},flush=True)
    time.sleep(60)
finally:
    open({str(saved)!r},"w").close()
"""
    assert run([sys.executable, "-c", script], False) == 130
    assert saved.exists()


def test_visual_reader_optional_follow_action(tmp_path):
    import shutil

    if not shutil.which("desktop-file-validate"):
        pytest.skip("Desktop tools not installed")
    folder, root = tmp_path / "menu", tmp_path / "Demo directory"
    tools = root / "tools"
    tools.mkdir(parents=True)
    exe = tools / "ilm-link"
    exe.write_text("#!/bin/bash\nexit 1\n")
    exe.chmod(0o755)
    install = ENTRIES["install"]
    file = folder / "equisymbol-glyphs.desktop"
    install(folder, root, glyphs=True)
    classic = file.read_bytes()
    with pytest.raises(OSError):
        install(folder, root, glyphs=True, follow=True)
    assert file.read_bytes() == classic
    (tools / "ilm-follow").hardlink_to(exe)
    file.write_bytes(classic + b"# customized\n")
    with pytest.raises(FileExistsError):
        install(folder, root, glyphs=True, follow=True)
    file.write_bytes(classic)
    install(folder, root, glyphs=True, follow=True)
    upgraded = file.read_text()
    assert (
        upgraded.startswith(classic.decode())
        and f'Exec="{tools}/ilm-follow"' in upgraded
    )
    assert upgraded.count("[Desktop Action NextPage]") == 1
    assert list(folder.iterdir()) == [file]
    install(folder, root, glyphs=True)
    install(folder, root, glyphs=True, follow=True)
    assert file.read_text() == upgraded
    install(folder, root, glyphs=True, remove=True)
    assert not file.exists()


def test_visual_reader_notices_action_preserves_desk(tmp_path, monkeypatch):
    import hashlib
    import shutil
    import json

    if not shutil.which("desktop-file-validate"):
        pytest.skip("Desktop tools not installed")
    folder, root = tmp_path / "menu", tmp_path / "User space"
    exe = root / "tools/ilm-link"
    exe.parent.mkdir(parents=True)
    exe.write_text("#!/bin/bash\nexit 1\n")
    exe.chmod(0o755)
    for v in ("ilm-follow", "ilm-course"):
        exe.with_name(v).hardlink_to(exe)
    install = ENTRIES["install"]
    file = folder / "equisymbol-glyphs.desktop"
    install(folder, root, glyphs=True, follow=True)
    classic = file.read_text()
    with pytest.raises(ValueError):
        install(folder, root, notices=True)
    with pytest.raises(OSError):
        install(folder, root, glyphs=True, notices=True)
    assert file.read_text() == classic
    course = root / ENTRIES["COURSE"]
    course.mkdir(parents=True)
    fit = course / "fit.json"
    fit.write_text(json.dumps(dict(weights=hashlib.sha256(b"test").hexdigest())))
    pin = hashlib.sha256(fit.read_bytes()).hexdigest()
    monkeypatch.setitem(install.__globals__, "NOTICE_PIN", pin)
    w = course / "update.safetensors"
    w.write_bytes(b"modified")
    with pytest.raises(ValueError):
        install(folder, root, glyphs=True, notices=True)
    w.write_bytes(b"test")
    install(folder, root, glyphs=True, notices=True)
    current = file.read_text()
    assert (
        current.count("[Desktop Action Notices]")
        == current.count("[Desktop Action NextPage]")
        == 1
    )
    assert f'Exec="{exe}"' in current
    assert (
        f'Exec="{exe.with_name("ilm-course")}" open "{course}" --pin {pin}' in current
    )
    for flags in (dict(follow=True), dict(notices=True), {}):
        install(folder, root, glyphs=True, **flags)
        assert file.read_text() == current
    file.write_text(current + "# private\n")
    with pytest.raises(FileExistsError):
        install(folder, root, glyphs=True, notices=True)
    file.write_text(current)
    install(folder, root, glyphs=True, remove=True)
    assert not file.exists()
