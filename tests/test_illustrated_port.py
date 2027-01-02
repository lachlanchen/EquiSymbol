"""No language weights needed to verify a linked release."""

import json
from pathlib import Path

import pytest

from tools import illustrated_port as p


def deposit(base, name, data):
    f = base / name
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(data)
    return p.base.identify(f)


def tree(where):
    root = where / "source"
    files = {"reader/entry": deposit(root, "reader/entry", b"reader")}
    record = dict(
        format=p.base.VERSION,
        revision="a" * 40,
        files=files,
        fonts={"x": 1},
        base={"y": 1},
    )
    _, prior = deposit(root, p.base.MANIFEST, json.dumps(record).encode())
    extension = {
        "reader/layers/figures": deposit(root, "reader/layers/figures", b"position")
    }
    spec = dict(format=p.VERSION, previous=prior, files=extension)
    deposit(root, p.MANIFEST, json.dumps(spec).encode())
    deposit(root, "training/examples", b"unavailable at inference")
    return root


def test_linked_files(tmp_path):
    root = tree(tmp_path)
    dest = tmp_path / "installed"
    state = p.install(dest, root)
    assert state == p.verify(dest, external=False, expected=state["sha256"])
    assert (dest / "reader/entry").samefile(root / "reader/entry")
    assert (dest / "reader/layers/figures").samefile(root / "reader/layers/figures")
    assert not (dest / "training").exists()
    files = [x for x in dest.rglob("*") if x.is_file()]
    assert len(files) == state["files"] == 4
    assert sum(x.stat().st_size for x in files) == state["bytes"]
    with pytest.raises(ValueError):
        p.install(dest, root)
    with pytest.raises(ValueError):
        p.verify(dest, external=False, expected="a" * 64)
    # Replace only the test installation's link.
    pth = dest / "reader/layers/figures"
    pth.unlink()
    with pytest.raises(ValueError):
        p.verify(dest, external=False)
    pth.write_bytes(b"rejected")
    with pytest.raises(ValueError):
        p.verify(dest, external=False)
    assert p.verify(root, external=False) == state


@pytest.mark.parametrize(
    "name",
    [
        "../trial",
        "/unrelated",
        "reader/entry",
        "",
        str(p.MANIFEST),
        str(p.base.MANIFEST),
    ],
)
def test_invalid_tree(tmp_path, name):
    root = tree(tmp_path)
    meta = root / p.MANIFEST
    spec = json.loads(meta.read_bytes())
    spec["files"][name] = p.base.identify(root / "reader/entry")
    meta.write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        p.install(tmp_path / "rejected", root)
    assert not (tmp_path / "rejected").exists()


def test_wrong_original(tmp_path):
    root = tree(tmp_path)
    previous = root / p.base.MANIFEST
    previous.write_bytes(previous.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        p.verify(root, external=False)


def test_incomplete_install_never_promoted(tmp_path, monkeypatch):
    root = tree(tmp_path)
    link = p.os.link

    def stop(name, *a, **kw):
        if Path(name).name == "figures":
            raise OSError("Simulated interrupted link")
        return link(name, *a, **kw)

    monkeypatch.setattr(p.os, "link", stop)
    with pytest.raises(OSError):
        p.install(tmp_path / "interrupted", root)
    assert set(tmp_path.iterdir()) == {root}


def test_replay_gate_distinguishes_shapes():
    from research.illustrated_port.build import replay_gate

    def info(n):
        return dict(
            archive=n, single=n, calls=n, same_across_shapes=n, identical_path=n
        )

    d = dict(
        spaces=dict(
            shape=info(12),
            counts=dict(picture_same=12, question_same=12),
            pass_all=True,
        ),
        figures=dict(
            shape=info(16),
            counts={
                k: dict(picture_same=8, question_same=8, plain_checked=2)
                for k in ("two", "four")
            },
            pass_all=True,
        ),
        numbers=dict(
            shape={k: info(12) for k in ("work", "number")},
            counts={k: dict(input_same=12) for k in ("work", "number")},
            pass_all=True,
        ),
    )
    trial = dict(verified=True, schedule_replay=True, replay=True, private=d)
    assert replay_gate(trial)["same_across_shapes"] == 52
    d["spaces"]["shape"].update(
        identical_path=11, changed_path=1, same_across_shapes=11
    )
    d["spaces"]["pass_all"] = False
    with pytest.raises(ValueError):
        replay_gate(trial)
    trial["replay"] = False
    assert replay_gate(trial)["same_across_shapes"] == 51
    d["spaces"]["shape"]["archive"] = 11
    with pytest.raises(ValueError):
        replay_gate(trial)
