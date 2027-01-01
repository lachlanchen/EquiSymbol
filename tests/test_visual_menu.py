from pathlib import Path
import shutil
import pytest
from tools import visual_menu as menu

pytestmark = pytest.mark.skipif(
    shutil.which("desktop-file-validate") is None
    or not (menu.ROOT / "tools/ilm-menu").exists(),
    reason="Linux launchers",
)


def test_safe_menu(tmp_path, monkeypatch):
    old, new = menu.entries(menu.ROOT)
    monkeypatch.setattr(menu, "verify", lambda _: None)
    target = tmp_path / menu.NAME
    link = tmp_path / "equisymbol"

    def change(**opts):
        return menu.switch(menu.ROOT, tmp_path, tmp_path, **opts)

    for _ in range(3):
        with pytest.raises(FileExistsError):
            change(write=True)
        if target.exists():
            target.unlink()
        if link.is_symlink():
            link.unlink()
        if _ == 0:
            target.write_bytes(old + b"Comment[en]=My local customization\n")
        elif _ == 1:
            target.write_bytes(old)
            link.symlink_to(Path("other"))
    target.write_bytes(old)
    check = change()
    assert check["active"] == check["previous"] != check["target"] and not link.exists()
    for i in range(2):
        result = change(write=True)
        assert result["active"] == result["target"] and result["terminal"]
        assert target.read_bytes() == new
    change(write=True, restore=True)
    assert (
        link.resolve() == menu.ROOT / "tools/equisymbol" and target.read_bytes() == old
    )
    target.unlink()
    target.symlink_to(link)
    with pytest.raises(FileExistsError):
        change(write=True)
