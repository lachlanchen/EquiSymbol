from collections import Counter
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image, ImageDraw
import numpy as np
import torch
import pytest
from safetensors.torch import save_file

from equisymbol import read_accepted as app
from equisymbol.visual_dialogue import accepted_ink as m, reading
from radial.ilm.tokens import vocabulary, Pieces
from radial.stream_folio import png
from research.bilingual_evidence import metrics
from research.surface_decision import emit as surface, native, seal as verified
from research.accepted_ink import emit, seal, score, recount, study, service


def test_proposals_and_two_independent_grades():
    torch.set_num_threads(1)
    solver = native.Solver()
    photo = Image.fromarray(
        np.random.default_rng(3).integers(0, 256, (36, 40, 3), dtype=np.uint8)
    )
    boxes = np.asarray(
        [
            [0, 0, 5, 7],
            [13, 10, 25, 16],
            [14, 10, 26, 16],
            [12, 10, 24, 16],
            [36, 30, 39, 32],
        ],
        np.int32,
    )
    d = {
        key: np.zeros(len(boxes), dtype=dt)
        for key, dt in surface.observed.ARRAY.items()
    }
    d.update(boxes=boxes, ids=np.arange(len(boxes), dtype=np.int32))
    d["blank"][:] = [1.05, 1, 0, 0, -999]
    d["answer"][0] = 0.65
    d["foreign_q"][0] = 1
    d["foreign_y"][0] = 2
    d["location"][2] = 2.4
    fields = surface.observed.scores(d)
    raw = surface.observed.Original(photo).choices(boxes, fields)
    record = dict(text="Lily", stop="close", valid=True)
    baseline, _ = surface.decide(solver, d, raw, photo, record)
    _, _, proof = verified.audit(solver, raw, d, np.asarray(photo), record, baseline)
    turn = dict(
        id="example",
        ordinal=0,
        rgb="demo",
        size=list(photo.size),
        paper=[0, 0, 640, 640],
        arrays="table",
        donor=1,
        sites=5,
    )
    heads = {k: m.Head().eval() for k in m.NAMES}
    with torch.no_grad():
        heads["normalised"].net[-1].bias.fill_(1.0)
    item, z = emit.issue(turn, d, photo, heads, baseline, proof["question"])
    args = (baseline, proof["question"], z)
    n, err = seal.audit(turn, d, np.asarray(photo), item, *args)
    assert n >= 2 and err < 1e-12
    bad = deepcopy(item)
    bad["arms"]["reference"]["glyph"] = "wrong"
    with pytest.raises((ValueError, AssertionError)):
        seal.audit(turn, d, np.asarray(photo), bad, *args)
    assert (
        item["arms"]["normalised"]["offer"] and not item["arms"]["reference"]["offer"]
    )
    counts = Counter()
    records = []
    for j in (0, 1, 1):
        truth = dict(evidence=metrics.quad(boxes[j]))
        alternative = dict(
            available=True,
            peak=j == 0,
            overlap=j == 1,
            reference=baseline["question_top"],
        )
        row = dict(item, available=True, rgb=str(j))
        row["grade"] = score.evaluate(row, truth, alternative)
        recount.audit(row, truth, alternative, counts)
        records.append(row)
    assert counts["questions"] == 3
    report = score.describe(records, 105)
    assert report["arms"]["reference"]["precision"] is None
    assert report["arms"]["overlap"]["hits"] == 2
    assert recount.recount(records, report, 105)["contrasts"] == 18


def test_optional_forced_and_public_cli(tmp_path):
    torch.set_num_threads(1)
    pic = Image.new("RGB", (256, 144), "#f3fbfe")
    ImageDraw.Draw(pic).text((80, 64), "Equilibrium  42", fill="#13122d")
    raw = png(pic)
    words = "What number follows the word?"
    head = m.Head().eval()
    reader = app.Reader(app.peak.Reader.load(), head, "simulation")
    page = reader.open(raw)
    no = page.ask(words)
    assert len(no.answer) == 0 and no.report["status"] == "declined"
    drained = tmp_path / "decline"
    no.save(drained)
    assert set(p.name for p in drained.iterdir()) == {"question.eqg", "reply.json"}
    q = reading.opaque((drained / "question.eqg").read_bytes())
    token = Pieces.native(vocabulary().encode(words))
    trial = page.ask(q, force=True)
    assert (
        trial.report["status"] == "forced"
        and trial.report == page.ask(token, force=True).report
    )
    with torch.no_grad():
        head.net[-1].bias.fill_(1.0)
    yes = page.ask(q)
    assert yes.report["offer"] and yes.answer == trial.answer
    folder = tmp_path / "requests"
    item = folder / "0"
    item.mkdir(parents=True)
    (item / "photo").write_bytes(raw)
    info = folder / "questions.json"
    study.c.save(info, [words])
    with TemporaryDirectory(dir=".") as temporary:
        root = Path(temporary).resolve()
        for line in Path("conditional-files.txt").read_text().splitlines():
            src = Path(line.removeprefix("/"))
            dest = root / src
            dest.parent.mkdir(exist_ok=True, parents=True)
            os.link(src, dest)
        for src in (
            service.RUNTIME,
            Path(m.__file__).resolve().relative_to(Path.cwd()),
        ):
            os.link(src, root / src)
        asset = root / m.ROOT / "reference.safetensors"
        asset.parent.mkdir(exist_ok=True)
        save_file(head.state_dict(), asset)
        binding = {str(app.peak.network.WEIGHTS): reader.pin}
        demo = dict(
            stage="fit",
            parameters=m.COUNT,
            bindings=binding,
            arms=dict(reference=dict(weights=study.c.sha(asset))),
        )
        receipt = root / app.RECEIPT
        receipt.parent.mkdir(exist_ok=True)
        h = study.c.save(receipt, demo)
        (root / "equisymbol/accepted_release.py").write_text(f"FIT={h!r}\n")
        run = service.command(root, folder, info, reader.pin)
    r = run["items"][0]
    assert r["two"]["glyph"] == yes.report["glyph"]
    assert r["one"]["offer"] and r["one"]["forced"]
    service.parent.verify_page(raw, item / "out", r["one"])
    service.parent.verify_page(raw, item / "cold", r["one"])
    service.parent.verify_page(raw, item / "optional", r["two"])
