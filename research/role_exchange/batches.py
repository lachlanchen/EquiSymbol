"""One clean pair per group of eight placements and prompts."""

import numpy as np
import torch
from research.visual_roles.batches import Course as Original, witnesses, geometry
from research.visual_phrases import learning as base
from research.evidence_geometry import train as prior, learning
from research.question_change import paths as d
from research.reading_transfer.batches import transfer
from . import course as c


def verify_plan(report):
    _, old, _, pairs = d.raw()

    def array(key):
        return np.load(c.FOLDER / key, allow_pickle=False)

    rows = array("index.npy")
    lengths = array("lengths.npy")
    parent = array("parent.npy")
    clean = old[parent]
    assert np.array_equal(clean["q"], rows["q"]) and (rows["p"] <= clean["p"]).all()
    assert (rows["count"] <= clean["count"]).all()
    family = parent.reshape(-1, 4, 2)
    assert (family == family[:, :1, :]).all()
    allowed = set(map(tuple, pairs.tolist()))
    linked = set(map(tuple, family[:, 0].tolist()))
    assert len(linked) == len(family) and linked <= allowed
    prior_lengths = np.load(base.p.PRIVATE / "lengths.npy", allow_pickle=False)[parent]
    plan = []
    unique = []
    offsets = []
    for epoch, p in enumerate(report["passes"]):
        order = c.order(rows, lengths, clean, prior_lengths, epoch)
        assert len(order) == p["count"] and base.signature(order) == p["signature"]
        plan.extend(order)
        for batch in order:
            ids = tuple(
                int(parent[batch.ids[j + k]]) for j in range(0, len(batch.ids), 8) for k in (0, 1)
            )
            unique.append(base.Pack(ids, len(ids) // 2, batch.width, batch.tokens, batch.labels))
        offsets.append(len(plan))
    assert len(offsets) == 2
    return rows, plan, offsets, unique


class Course(Original):
    def __init__(self, device, pin):
        record = c.verify(pin)["summary"]
        rows, self.plan, self.epochs, panels = verify_plan(record)
        self.device = device
        self.clean = base.Course(prior.START, device)
        self.clean.plan = panels
        self.rows = torch.from_numpy(rows.view("<u4").reshape(-1, 6).astype(np.int64)).to(device)
        self.vocabulary = record["entries"]
        assert self.vocabulary == len(self.clean.optics)

        def load(key, width=None, dtype="<i2"):
            shape = (-1,) if width is None else (-1, width)
            return transfer(c.FOLDER / key, dtype, shape, device)

        self.images = load("print")
        self.signs = torch.from_numpy(np.load(c.FOLDER / "signs.npy", allow_pickle=False)).to(device)
        self.sequences = load("phrases", base.WIDTH)
        self.owner = load("marks")
        self.side = load("matching")
        self.answers = load("answers", dtype="<i4")
        assert record["cells"] == len(self.images) == len(self.owner) == len(self.side)
        assert record["sites"] == len(self.answers)
        signs = torch.as_tensor(witnesses(), device=device, dtype=self.clean.optics.dtype)
        self.ink = torch.cat((self.clean.optics, signs), 0)
        assert len(self.ink) < 65536 and signs.shape == (52324, 384) and torch.isfinite(signs).all()
        self.position = torch.from_numpy(geometry()).to(device)
        self.shift = torch.arange(10, device=device)
        self.weights = torch.tensor(learning.LANGUAGE, device=device)
