"""Exercise the public switching interface before real updates are available."""

from types import SimpleNamespace
from hashlib import sha256
from threading import RLock
from pathlib import Path
from safetensors.torch import save
import pytest
import torch
from equisymbol import read_transport as app
from equisymbol.visual_dialogue import reading, shared_reader, exchange
from equisymbol.visual_dialogue.ink_transport import SIZE, WIDTH, RANK
from research.ink_transport import desk, judge, operate
from research.sightline import checkout


def test_all_requests_are_physical_and_unlabelled():
    jobs = desk.requests()
    assert (len(jobs["questions"]), len(jobs["ordinary"])) == (16, 8)
    assert all(set(e) == {"id", "question", "source"} for e in jobs["questions"])
    text = (
        jobs["ordinary"]
        + [item["question"] + shared_reader.SUFFIX for item in jobs["questions"]]
        + [operate.COPY]
    )
    for line in text:
        request = reading.take(line)
        assert request.spelling() == line
        assert reading.restore(request.assets()).glyphs == request.glyphs
        assert exchange.preview(request.glyphs).startswith(b"\x89PNG")


def test_user_interface(tmp_path):
    for method in ("odds", "state"):
        arm, args = app.arguments(
            [
                "--map",
                method,
                "--text",
                "测试",
                "--sight",
                "--out",
                str(tmp_path / "out"),
            ]
        )
        assert method == arm and args.sight and args.parts == [("--text", "测试")]
    arm, args = app.arguments(["--serve"])
    assert arm == "odds" and args.serve
    for key in ("--tokens", "--image", "--glyphs"):
        arm, args = app.arguments(
            [
                key,
                "source",
                "--page",
                "diagram.png",
                "--photo",
                "--out",
                str(tmp_path / "result"),
            ]
        )
        assert args.parts == [(key, "source")]
    with pytest.raises(SystemExit):
        app.arguments(["--map", "state", "--arm", "ink", "--serve"])
    with pytest.raises(SystemExit):
        app.arguments(["--drawings", "--serve"])


def test_real_adapter_dispatch_and_error_unwind(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "FOLDER", tmp_path)
    head = torch.nn.Linear(WIDTH, 3, bias=False).eval().requires_grad_(False)
    head.weight.data.fill_(1 / WIDTH)
    base = SimpleNamespace(
        net=SimpleNamespace(lm_head=head, training=False, device=torch.device("cpu")),
        proc=None,
        camera=SimpleNamespace(eye=object()),
        lock=RLock(),
        about={"source": "fixture", "components": {"backbone": head.weight.numel()}},
    )
    x = torch.zeros(1, 1, WIDTH)
    blob = save(
        dict(
            left=torch.zeros(WIDTH, RANK),
            right=torch.zeros(RANK, WIDTH),
            bias=torch.ones(WIDTH),
        )
    )
    (tmp_path / "odds.safetensors").write_bytes(blob)
    pins = dict(odds=sha256(blob).hexdigest())
    before = head(x)
    with pytest.raises(ArithmeticError):
        with app.adapted(base, "odds", pins) as r:
            assert isinstance(r, shared_reader.Reader) and r.lock is base.lock
            assert r.about["parameters"] == head.weight.numel() + SIZE
            assert r.net is base.net and r.about["adapter_sha256"] == pins["odds"]
            assert (r.net.lm_head(x) == 1).all()
            with pytest.raises(ValueError):
                with app.adapted(r, "odds", pins):
                    pass
            raise ArithmeticError("interrupt")
    assert not head._forward_pre_hooks and torch.equal(before, head(x))
    with pytest.raises(ValueError):
        with app.adapted(base, "odds", dict(odds="0" * 64)):
            pass


def test_route_and_score():
    raw = dict(text="ABC", answer="abc", png="example", complete=True)
    assert judge.matches(raw, " ＡBc ")
    assert not judge.matches(dict(raw, complete=False), "ABC")
    assert judge.literal(raw, raw)
    assert not judge.literal(dict(raw, png="other"), raw)
    assert not judge.literal(dict(raw, complete=False), raw)
    assert not judge.literal(dict(raw, text="Abc"), raw)
    assert Path("equisymbol/sightline_model.py") in checkout.list_files(
        Path("sightline-model-files.txt").read_text()
    )
