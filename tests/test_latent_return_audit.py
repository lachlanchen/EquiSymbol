from collections import Counter
from zipfile import ZipFile
import numpy as np
from PIL import Image
import torch

from equisymbol.visual_dialogue import latent_return as m, reading
from equisymbol import read_latent_return as cmd
from research.latent_return import emit, seal, score, recount, observe


def test_end_to_end(tmp_path, monkeypatch):
    torch.manual_seed(41)
    eye = m.field.Model().eval()

    def mock(_net, y, c):
        return torch.zeros(len(y), m.GROUPS, 384, dtype=torch.float16)

    monkeypatch.setattr(m, "context", mock)
    photo = Image.fromarray(
        np.random.default_rng(44).integers(256, size=(124, 290, 3), dtype=np.uint8)
    )
    heads = {k: m.Head().eval() for k in m.ARMS}
    with torch.no_grad():
        heads["predict"].out[-1].weight.normal_()
    model = m.Reader(eye, None, heads["predict"])
    question = "What is printed?"
    row = dict(
        ordinal=0,
        donor=1,
        id=44,
        language="en",
        question=question,
        rgb="test",
        size=list(photo.size),
    )
    peer = dict(row, ordinal=1, donor=0, question="What colour is the ink?")
    p, z, data = emit.issue(row, peer, photo, eye, None, heads)
    p["arrays"] = "fixture"
    old = {k: v.copy() for k, v in data.items()}
    old["question"][0] += 0.01
    with ZipFile(tmp_path / "check.zip", "x") as out:
        emit.verify_grid(0, p, old, data, out)
    with ZipFile(tmp_path / "check.zip") as src:
        d = emit.amend(p, old, src)
    assert all(np.array_equal(d[k], v) for k, v in data.items())
    counts = Counter()
    old = dict(
        arrays=p["arrays"],
        donor=1,
        sites=len(d["ids"]),
        cue={
            k: dict(sha=x)
            for k, x in zip(("question", "foreign_q"), p["cue"], strict=True)
        },
        arms={"question": p["arms"]["eye"]},
    )
    assert seal.audit(old, d, np.asarray(photo), p, z, counts) > 0
    assert counts["control_indices"] == counts["control_pixels"] == 1
    assert counts["changed_question"] == 1
    x, y, r, t = p["arms"]["eye"]["box"]
    target = dict(evidence=[x, y, r, y, r, t, x, t])
    other = dict(available=True, peak=True, reference=p["arms"]["direct"])
    p["grade"], p["limits"] = score.evaluate(p, target, other, d)
    assert p["grade"]["eye"]["hit"] == 1 and p["limits"]["representative"]
    recount.audit(p, target, other, d, counts)
    rows = [p, dict(p, rgb="another"), p]
    summary = score.describe(rows, 42)
    assert recount.recount(rows, summary, 42)["contrasts"] == 16
    client = cmd.Reader(model, "fixture").open(photo)
    out = client.ask(question)
    assert out.glyph.digest == p["arms"]["predict"]["glyph"]
    out.save(tmp_path / "pack")
    raw = (tmp_path / "pack" / "question.eqg").read_bytes()
    assert client.ask(reading.opaque(raw)).report == out.report


def test_teacher(monkeypatch):
    torch.manual_seed(1754)
    monkeypatch.setattr(
        m,
        "context",
        lambda _d, y, c: torch.zeros(len(y), m.GROUPS, 384, dtype=torch.float16),
    )
    eye = m.field.Model().eval()
    x = dict(
        grey=torch.full((1, 1, 640, 640), 95, dtype=torch.uint8),
        colour=torch.full((1, 2, 160, 160), 128, dtype=torch.uint8),
        paper=torch.tensor([[0.0, 127.0, 640.0, 513.0]]),
        label=torch.tensor([[0.0, 0.5, 1.0, 1.0]]),
        strips=torch.randint(255, (1, 4, m.field.g.H, m.field.g.W), dtype=torch.uint8),
    )
    swap = torch.full_like(x["strips"][:, 3:], 255)
    with torch.inference_mode():
        a = observe.batch(eye, None, x, swap)
        observe.audit({}, a)
        x["strips"][:, 3:] = swap
        b = observe.batch(eye, None, x, swap)
    assert not np.array_equal(a["real"], b["real"])
    assert np.array_equal(a["other"], b["real"])
    for k in a.keys() - {"real"}:
        assert np.array_equal(a[k], b[k])
