"""Exercise the visual memory branch on a tiny local transformer with the real alphabet."""

from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace as S

import pytest
import torch

from equisymbol import ilm_memory as m
from test_reading_desk import owner as deterministic_end, outcome  # noqa: F401

import test_shared_reader as fixtures

loaded, page = fixtures.loaded, fixtures.page


def test_manifest(tmp_path):
    p = tmp_path / "release.json"
    p.write_text(
        json.dumps(dict(models={"level": {}, "detail": {}}, parameters=m.v.COUNT))
    )
    pin = sha256(p.read_bytes()).hexdigest()
    assert m.read_card(p, pin)["parameters"] == 6553600
    with pytest.raises(ValueError):
        m.read_card(p, None)
    p.write_text("{}")
    with pytest.raises(ValueError):
        m.read_card(p, pin)


def test_interface():
    shell = m.shell().decode()
    assert all(shell.count(f'value="{a}"') == 1 for a in ("level", "detail"))
    for arm in (*m.recipes.WRITERS, *m.EXTRA):
        assert (
            m.parse(["--ask", "Why?", "--arm", arm, "--out", "/unused-output-x"]).arm
            == arm
        )
    with pytest.raises(SystemExit):
        m.parse(["--serve", "--arm", "detail"])


@pytest.fixture
def desk(loaded):
    if not Path(".local/multimodal/base/tokenizer.json").is_file():
        pytest.skip("requires local vocabulary")
    loaded.proc.tokenizer.convert_tokens_to_ids = {
        "<|vision_start|>": 151652,
        "<|vision_end|>": 151653,
    }.__getitem__
    gate = S(turn=lambda **_: nullcontext(), base=loaded)
    w = m.Writers.__new__(m.Writers)
    w.app = S(
        _gate=gate,
        _desk=S(reader=loaded),
        reader=loaded,
        about=loaded.about,
        policy=None,
        columns=None,
        library=None,
    )
    w.pins = {a: a * 10 for a in m.v.ARMS}
    v = loaded.net.model.language_model.layers[-1].self_attn.v_proj
    w._units = {}
    for a in m.v.ARMS:
        u = m.v.Memory(a, blocks=1, width=v.in_features, out=v.out_features, rank=2)
        u.requires_grad_(False).eval()
        u.transforms[0].B.normal_()
        w._units[a] = u
    return w


def test_branch(desk, page):
    start = m.recipes.identity(desk.app, "original")
    for arm in m.v.ARMS:
        info, files = desk.issue(arm, "What?", page=page, limit=2)
        assert info["model"]["adapter_sha256"] == desk.pins[arm]
        assert (
            info["system"]["parameters"]
            == sum(desk.app.about["components"].values()) + m.v.COUNT
        )
        assert all(sha256(v).hexdigest() == info["files"][k] for k, v in files.items())
        assert {"answer.png", "answer.eqg", "question.png", "page.png"} <= files.keys()
        assert m.recipes.identity(desk.app, "original") == start


def test_reject_cross(desk):
    with pytest.raises(ValueError):
        desk.ask("level", "X", history=S(arm="detail"), follow=True)
    with pytest.raises(ValueError):
        desk.ask("level", "X", history=S(arm="level", key=None), follow=True)
    with pytest.raises(ValueError):
        desk.ask("unknown", "X")


def test_rollback(desk):
    start = m.recipes.identity(desk.app, "original")
    with pytest.raises(InterruptedError):
        desk.ask(
            "detail",
            "Test",
            limit=2,
            before_feedback=lambda i, d: (_ for _ in ()).throw(InterruptedError()),
        )
    assert m.recipes.identity(desk.app, "original") == start
    assert not desk.get("detail").busy
    with pytest.raises(RuntimeError):
        with desk.field("level"):
            with torch.no_grad():
                desk.get("level").transforms[0].B.zero_()


def test_tabs(desk):
    with m.Room(desk, 0) as room:
        log = []
        for i, arm in enumerate(m.v.ARMS):
            hello = room.dispatch(str(i), {"op": "hello"}, log.append)
            args = dict(
                op="write",
                arm=arm,
                input={"kind": "text", "value": "Which?"},
                sight=True,
                limit=2,
                version=hello["version"],
                tab=hello["tab"],
            )
            answer = room.dispatch(str(i), args, log.append)
            assert answer["answer"]["trace"]["arm"] == arm
            with pytest.raises(ValueError):
                room.dispatch(str(i), args, log.append)
        assert len(room.tabs) == 2
        assert any(e["event"] == "mark" for e in log)


@pytest.mark.parametrize("arm", m.v.ARMS)
def test_cell_feedback_and_reentry(desk, page, arm, request):
    request.getfixturevalue("deterministic_end")
    n = m.reading_notebook
    other = "level" if arm == "detail" else "detail"
    # Keep one attention cache under one continuous adapter lease as a reference.
    with desk.field(arm) as (r, _):
        nb = n.Notebook(r)
        a = nb.ask("Which?", page=page, sight=True, mode="whole")
        b = nb.ask("Show more", follow=True, sight=True, mode="whole")
    first, h = desk.ask(arm, "Which?", page=page)
    assert h is not None and outcome(a.reply) == outcome(first.reply)
    old = n.clone(h.state.history)
    desk.ask(other, "Why?", page=page)
    with pytest.raises(ValueError):
        desk.ask(other, "Which?", history=h, follow=True)
    next_turn, new = desk.ask(arm, "Show more", history=h, follow=True)
    assert outcome(b.reply) == outcome(next_turn.reply)
    assert n.same_bits(old, h.state.history)
    assert n.same_bits(new.state.history, nb.history)
    assert next_turn.reply.turn.result.reused == old.n
    desk.get(arm).transforms[0].B.normal_()
    with pytest.raises(ValueError):
        desk.ask(arm, "More?", history=new, follow=True)


@pytest.fixture
def miniature_forecast(desk, monkeypatch):
    # Real before/after hooks with the fixture's width instead of the 8B width.
    g, r, s = m.gain, m.rotation, m.span
    net = desk.app._gate.base.net.model
    layers = net.language_model.layers
    n = layers[-1].input_layernorm.weight.numel()
    monkeypatch.setattr(g, "START", len(layers) - 1)
    monkeypatch.setattr(g, "BLOCKS", 1)
    monkeypatch.setattr(
        g,
        "layers",
        lambda root: {
            k: getattr(root.language_model.layers[i], name)
            for k, i, name in g.address()
        },
    )
    monkeypatch.setattr(r, "WIDTH", n)
    monkeypatch.setattr(r, "SITES", 1)
    monkeypatch.setattr(s, "WIDTH", n)
    check = s.inspect
    monkeypatch.setattr(s, "inspect", lambda x: check(x, width=n))
    p = r.Rotation("plane").eval().requires_grad_(False)
    p.vectors[:, 1].normal_(0, 0.12)
    engine = s.Line(p, torch.zeros(n + 1))
    monkeypatch.setattr(m.recipes.gain_release, "ORIGIN", g.identity(g.snapshot(net)))
    desk._units["line"] = engine
    desk.pins["line"] = "test"
    return engine


@pytest.mark.parametrize("enabled", [True, False])
def test_line(desk, miniature_forecast, enabled, page, request):
    request.getfixturevalue("deterministic_end")
    reader = desk.app._gate.base
    u = miniature_forecast
    u.weights[0, -1] = float(enabled)
    with torch.inference_mode(), (
        u.plane.apply_to(reader.net.model) if enabled else nullcontext()
    ):
        old = m.speech.Dialogue(reader)
        a = old.ask("What?", page=page, sight=True)
        b = old.ask("Which?", follow=True, sight=True)
    first, state = desk.ask("line", "What?", page=page)
    assert first.plan["selection"]["plane"] is enabled
    assert not first.plan["selection"]["retained"]
    assert outcome(first.reply) == outcome(a.reply)
    follow, new = desk.ask("line", "Which?", follow=True, history=state)
    assert follow.plan["selection"]["retained"]
    assert follow.reply.turn.result.reused == state.state[1].n
    assert outcome(follow.reply) == outcome(b.reply)
    assert m.reading_notebook.same_bits(old.history, new.state[1])
    u.weights[0, -1] = 1.0 - float(enabled)
    with pytest.raises(ValueError, match="changed"):
        desk.ask("line", "hello", history=new, follow=True)


def test_line_interrupted(desk, miniature_forecast):
    with pytest.raises(InterruptedError):
        desk.ask(
            "line",
            "Go",
            before_feedback=lambda i, d: (_ for _ in ()).throw(InterruptedError()),
        )
    assert not miniature_forecast.busy
    assert not miniature_forecast.plane.in_use
    info, _ = desk.issue("line", "Hi", limit=1)
    assert info["query"]["selection"]["plane"] is False
    assert info["system"]["components"]["forecast"] == 4097
    assert info["model"]["components"]["plane"] == 81920


def test_cited_shape_order_and_pixels(desk):
    from test_visible_prefix import material

    f = material().strip_labels()
    raw = m.pack(m.visible.Folio(f.cells + f.cells))
    flags = [dict(cell=i, digest=f.cells[i % 2].digest) for i in (0, 2, 3)]
    wanted = m.citations(raw, flags)
    for broken in (
        list(reversed(flags)),
        flags + [flags[-1]],
        [dict(flags[0], digest="x")],
        [dict(flags[0], cell=True)],
    ):
        with pytest.raises(ValueError):
            m.citations(raw, broken)
    q = m.reading.take(m.reading.opaque(wanted))
    out, files = desk.issue("observe", "Which?", page=q, limit=2)
    assert files["prefix.eqg"] == wanted
    assert out["order"] == [x["digest"] for x in flags]
    assert m.reading.opaque(files["answer.eqg"]).cells[:3] == q.glyphs.cells
    with pytest.raises(ValueError):
        desk.issue("observe", "What?")
    with pytest.raises(ValueError):
        desk.issue("observe", "What?", page=q, sight=False)
    with pytest.raises(ValueError):
        m.pack(m.visible.Folio(f.cells * 33))


def test_generated_web_script():
    import subprocess

    js = m.scripts()
    assert js.count(b"Ask about these drawings") == 1
    subprocess.run(["node", "-c"], input=js, check=True)
    assert 'value="observe"' in m.shell().decode()


def test_observe_turn(desk):
    from test_visible_prefix import material

    src = m.pack(material().strip_labels())
    events = []
    with m.Room(desk, 0) as room:

        def call(op, **args):
            nonlocal state
            state = room.dispatch(
                "one",
                dict(op=op, version=state["version"], tab=state["tab"], **args),
                events.append,
            )

        state = room.dispatch("one", {"op": "hello"}, events.append)
        call("put", field="page", input=dict(kind="glyphs", value=m.ui.encoded(src)))
        call(
            "write",
            arm="observe",
            input=dict(kind="text", value="Explain"),
            limit=2,
            sight=True,
        )
        o = state["answer"]
        assert not state["follow"] and o["drawings"] == m.ui.encoded(src)
        assert (
            m.reading.opaque(m.b64decode(o["stream"])).cells[:2]
            == m.reading.opaque(src).cells
        )
        assert len([e for e in events if e["event"] == "mark"]) == o["count"]


def test_in_browser_paragraph():
    import io
    from PIL import Image
    from equisymbol import space_glyphs
    from equisymbol.visual_dialogue import ink
    from radial.stream_folio import Folio, Glyph

    glyphs = Folio(
        (
            ink.letter("a"),
            ink.letter(" "),
            Glyph.from_image(Image.new("RGBA", (86, 55), (2, 7, 55, 110))),
        )
    )
    packet = m.visible.Carrier.make(m.visible.lexicon(), glyphs)
    raw, cuts = m.paragraph(packet.payload)
    with Image.open(io.BytesIO(raw)) as img:
        assert space_glyphs.recover(img, json.loads(cuts)) == packet.payload
    assert json.loads(cuts)["source"] == packet.ink.fingerprint
    assert b"Read as image" in m.scripts()
    assert (
        m.paragraph(m.visible.Carrier.make(m.visible.lexicon(), Folio(())).payload)
        is None
    )


def test_shelf_selection(tmp_path):
    common = ["--ask", "How did the character change?", "--out", str(tmp_path / "new")]
    assert m.parse(["--serve", "--shelf"]).shelf
    assert m.parse(common + ["--mode", "illustrate", "--shelf"]).arm == "original"
    for args in (
        ["--shelf"],
        ["--mode", "illustrate", "--shelf", "--page", "x"],
        ["--mode", "evidence"],
        ["--mode", "illustrate", "--arm", "level"],
        ["--mode", "illustrate", "--readback"],
        ["--caption", "spelling"],
    ):
        with pytest.raises(SystemExit):
            m.parse(common + args)


def test_source_kept(desk, monkeypatch, tmp_path):
    from equisymbol import space_glyphs

    book = m.reading.take("ABCD").glyphs

    def selection(*args, **kwargs):
        assert kwargs["mode"] == "illustrate"
        files = {"sheet.png": b"original numbered page", "answer.eqg": m.pack(book)}
        return dict(
            answer=dict(
                aligned=[dict(cell=x, digest=book.cells[x].digest) for x in (0, 2)]
            ),
            files={k: sha256(v).hexdigest() for k, v in files.items()},
        ), files

    monkeypatch.setattr(m.base, "issue", selection)
    info, files = desk.issue("original", "Question", mode="illustrate")
    dst = tmp_path / "illustrate"
    m.exchange.save(dst, info, files)
    assert (dst / "reference.png").read_bytes() == b"original numbered page"
    assert space_glyphs.unpack(dst) == m.pack(book)
    assert (dst / "drawings.eqg").read_bytes() == m.pack(m.reading.take("AC").glyphs)
    assert all(sha256(files[k]).hexdigest() == pin for k, pin in info["files"].items())
