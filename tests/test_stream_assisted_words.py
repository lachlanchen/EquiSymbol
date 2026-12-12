"""Physical feedback through small architecture fixtures, without any answer examples."""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace as Obj
import threading
import json
from PIL import Image
import pytest
import torch
from radial.stream_assisted_words import Writer
from radial.stream_foreign import Reader
from radial.stream_foreign_words import FIRST
from radial.stream_mixed_writer import Offset
from radial.stream_folio import Folio
from radial.stream_exchange import loads

language = run_path(str(Path(__file__).with_name("test_stream_foreign.py")))["language"]
state = run_path(str(Path(__file__).with_name("test_stream_foreign_words.py")))["state"]


@pytest.fixture(scope="module")
def fixture(language, state):
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    cfg = Qwen3VLVisionConfig(
        depth=3,
        hidden_size=32,
        intermediate_size=64,
        out_hidden_size=256,
        num_heads=4,
        num_position_embeddings=16,
        deepstack_visual_indexes=[0],
    )
    cfg._attn_implementation = "sdpa"
    native, qwen, drawings = state
    vision = Qwen3VLVisionModel(cfg).eval()
    agent = Obj(
        joint=native,
        partner=Obj(
            net=Obj(model=Obj(language_model=language, visual=vision)), basis="direct", channel=qwen
        ),
        guard=threading.RLock(),
    )
    stroke = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(48 * 48, 32)).eval()
    stroke.output = 32
    extension = Reader(language.config, 288).eval()
    with torch.no_grad():
        extension.gate.weight.zero_()
        extension.gate.bias.fill_(9)
    return Writer(agent, Obj(model=stroke, views=1), extension), drawings


def test_color_and_alpha_survive_two_causal_steps(fixture, tmp_path):
    writer, drawings = fixture
    notifications = []

    # Controlled perturbation belongs to this fixture alone. Each response uses
    # real attention and the same frozen test weights for both runs.
    def one(k):
        return writer(
            drawings,
            "Show the second one",
            limit=2,
            history=[("q", "a")],
            edit=Offset(k, 40, 0),
            notify=lambda s, c: notifications.append((s, c)),
        )

    a, b = one(0), one(1)
    assert a.steps[0].action == FIRST and b.steps[0].action == FIRST + 1
    assert a.prompt == b.prompt and a.steps[1].field != b.steps[1].field
    assert [writer.channel.known(g) for g in a.visual.cells] == [None, None]
    assert notifications[0][1].rgba == a.visual.cells[0].rgba == drawings.cells[0].rgba
    assert notifications[2][1].rgba == b.visual.cells[0].rgba == drawings.cells[1].rgba
    assert len(a.occurrences) == 2 and a.projection == "\ufffc\ufffc"
    a.write(tmp_path / "first", writer.joint)
    record = json.loads((tmp_path / "first/trace.json").read_bytes())
    assert record["images"][0]["id"] == FIRST
    assert record["edited"] and not record["hidden"]
    restored = writer.joint.read(loads((tmp_path / "first/answer.eqg").read_bytes(), writer.joint))
    assert restored.cells.fingerprint == a.visual.fingerprint
    with Image.open(tmp_path / "first/drawing-000.png") as im:
        assert im.convert("RGBA").tobytes() == drawings.cells[0].rgba


def test_boundaries(fixture):
    writer, drawings = fixture
    with pytest.raises(ValueError):
        writer("No drawings here", limit=4)
    with pytest.raises(ValueError):
        writer(drawings, limit=True)
    with pytest.raises(ValueError):
        writer(drawings, edit=Offset(2, 1), limit=1)
    ab = Folio((drawings.cells[0], drawings.cells[1], drawings.cells[0]))
    r = writer(ab, limit=1, edit=Offset(2, 38))
    assert len(r.occurrences) == 3 and r.result.addresses == (0,)
