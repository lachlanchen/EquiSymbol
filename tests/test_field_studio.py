"""Coverage of opt-in modes without involving any learned model."""

from types import SimpleNamespace
from threading import Lock
from hashlib import sha256
from pathlib import Path
import pytest
from equisymbol.field_studio import answers, interface
from equisymbol.field_studio.release import Modes
from equisymbol.field_studio.workspace import Workspace


class Stub:
    def __init__(self):
        self.lock = Lock()
        self.calls = []
        self.large = False
        self.digest = "fixture"
        self.app = SimpleNamespace(app="studio")

    def open(self, value):
        self.calls.append(("open", value))
        self.large |= value
        return 0.1

    def submit(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return "unmodified"

    def close(self):
        self.calls.append("closed")


def test_closed_features():
    guard = Modes()
    assert not guard.any
    assert not guard.accepts("recall")
    host = Stub()
    app = Workspace(host, guard)
    for operation, kwargs in [
        ("recall", {}),
        ("paths", {}),
        ("read", {"layout": "paragraph"}),
        ("answer", {"layout": "paragraph", "question": "q"}),
    ]:
        with pytest.raises(ValueError):
            app.submit("x", operation, **kwargs)
    assert not host.calls
    assert app.submit("x", "answer", "q", layout="quick-rows") == "unmodified"
    assert host.calls == [
        (("x", "answer", "q"), dict(layout="quick-rows", temporary=False))
    ]
    app.close()
    assert host.calls[-1] == "closed"


def test_sources_require_two_digests():
    for f, s in [("a" * 64, None), ("f" * 63, "b" * 64), ("p" * 64, "b" * 64)]:
        with pytest.raises(ValueError):
            Modes(f, s)
    with pytest.raises(ValueError):
        Modes(mixed="yes")
    assert Modes("a" * 64, "f" * 64).direct


def test_origin_mode(monkeypatch):
    host = Stub()
    features = Modes("a" * 64, "c" * 64, paths=True)
    app = Workspace(host, features)
    used = []

    def origin(*args):
        used.append(args)
        return SimpleNamespace(report={})

    monkeypatch.setattr(answers, "single", origin)
    for operation in ("recall", "paths"):
        for kwargs in (
            dict(temporary=True),
            dict(question="q"),
            dict(layout="quick-rows"),
        ):
            with pytest.raises(ValueError):
                app.submit("x", operation, **kwargs)
    assert not host.calls and not used
    result = app.submit(b"eqread01", "paths", ordinal=73)
    assert result.report["writer_loaded"] and result.report["loading_seconds"] == 0.1
    assert used == [("studio", b"eqread01", "paths", features, "rows", 73)]
    assert app.submit("x", "recall").report["path"] == "writer"
    assert len(host.calls) == 2


def test_browser_disables_missing_features():
    js = Path("equisymbol/studio_ink/ui/studio.js").read_bytes()
    for profile in (Modes(), Modes(paths=True, mixed=True), Modes("a" * 64, "d" * 64)):
        import json

        source = interface.client(js, profile)
        assert json.dumps(profile.flags()).encode() in source
        assert b"ACTIVE_OPTIONS" not in source and b"SET_DEFAULT" not in source
        assert (b"paragraphTip" in source) == profile.mixed
    with pytest.raises(ValueError):
        interface.client(js + b" ", Modes())


def test_refuse_changed_update(monkeypatch):
    import torch
    from equisymbol.studio_ink import assets

    t = torch.tensor([0.2, 0.1], dtype=torch.float32)
    expected = sha256(b"x" + t.numpy().tobytes()).hexdigest()
    tasks = SimpleNamespace(
        net=SimpleNamespace(delta_state=lambda: dict(x=t)), deltas={"reader": dict(x=t)}
    )
    tasks.select = lambda key: setattr(tasks, "current", key)
    monkeypatch.setattr(assets, "tensors", lambda key, pin: dict(x=t))
    assert (
        answers.adopt(tasks, Modes("b" * 64, expected)) == "b" * 64
        and tasks.current == "ask"
    )
    with pytest.raises(ValueError):
        answers.adopt(tasks, Modes("b" * 64, "0" * 64))
    assert tasks.current is None and "ask" not in tasks.deltas


def test_unchanged_winning_strip(monkeypatch):
    from equisymbol.calculation_paths.choice import choose

    def echo(tape, r):
        return SimpleNamespace(text=r["text"], eqr=r["text"].encode())

    monkeypatch.setattr(answers, "strip", echo)
    paths = [dict(text="2+8=10|10", stop="eos")] + [
        dict(text=f"{i}*2={i*2}|4", stop="eos") for i in range(8)
    ]
    vote = choose(paths)
    assert vote["index"] == 1
    result = answers.paths_info(None, paths, vote, 97)
    assert result["paths"][1]["text"] == "0*2=0|4"
    assert result["support"] == 8 and result["ordinal"] == 97
    with pytest.raises(ValueError):
        answers.paths_info(None, paths, {**vote, "index": 0}, 97)


def test_argument_scope():
    from equisymbol.field_studio.__main__ import options
    from equisymbol.glyph_studio import profile

    profile.enable()
    enabled = Modes("0" * 64, "9" * 64, True, True)
    for k in ("recall", "paths", "paragraph"):
        _, action, p, _, opt = options(["--" + k, "--text", "test"], enabled)
        assert action == k and p == "test"
        if k == "paragraph":
            assert opt.layout == k
        else:
            assert opt.mode == k
    with pytest.raises(SystemExit):
        options(["--paths", "--text", "q"], Modes())
    with pytest.raises(SystemExit):
        options(["--paths", "--mode", "number", "--text", "q"], enabled)
    with pytest.raises(SystemExit):
        options(["--quick", "--text", "page"], enabled)


def test_mixed_observation_never_pins_earlier_cpu_session(monkeypatch):
    from equisymbol.glyph_studio import profile

    profile.enable()
    from equisymbol.mixed_quotes import studio

    seen = []

    class Page:
        def __init__(self, app):
            self.earlier = app

        def submit(self, *args, **kwargs):
            seen.append(self.earlier.app)
            return SimpleNamespace(report={})

    monkeypatch.setattr(studio, "Paragraph", Page)
    host = Stub()
    app = Workspace(host, Modes(mixed=True))
    r = app.submit("source", "read", layout="paragraph")
    assert not r.report["writer_loaded"] and app.paragraph is None
    host.app = SimpleNamespace(app="ready")
    assert (
        app.submit("source", "answer", "when", layout="paragraph").report["path"]
        == "writer"
    )
    assert seen == ["studio", "ready"]
    assert host.calls == [("open", False), ("open", True)]


def test_unexpected_client_rejected():
    raw = Path("equisymbol/studio_ink/ui/studio.js").read_bytes()
    assert b"/tour.png" not in interface.client(raw, Modes(paths=True))
    with pytest.raises(ValueError):
        interface.client(raw.replace(b"tour.png", b"other.png"), Modes(paths=True))


def test_paragraph_uses_only_the_aligned_panel(tmp_path, monkeypatch):
    monkeypatch.setattr(interface.page, "script", lambda _: b"")
    panel = tmp_path / "alternate.js"
    panel.write_bytes(b"const otherParagraphPanel = true")
    assert panel.read_bytes() not in interface.client(b"", Modes(), panel)
    assert b"paragraphTip" in interface.client(b"", Modes(mixed=True))
    other = interface.client(b"", Modes(mixed=True), panel)
    assert b"paragraphTip" not in other and panel.read_bytes() in other
