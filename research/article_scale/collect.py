"""Batch frozen visual state extraction from full training articles only."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from equisymbol.article_scale import Article, Optics, WIDTH, observe, geometry, target, windows
from equisymbol.phrase_reader import Field
from equisymbol.phrase_system import System
from equisymbol.visual_runs import expected
from radial.ilm.paper import BookInput
from research.one_field import common as c
from research.overlap_reading import emit as prior, inputs as p
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read, write
from research.stream_runtime import job
from research.train_stream_corpus import energy

from . import sources as r, pages

DIR = r.HOME / "training"
OUT = r.PUBLIC / "features.json"
FILES = ("fields.f32", "labels.npz")
BATCH = 32


def bind(pin):
    published = pages.checked(pin)
    source = published["bindings"]["sources"]
    doc = r.check(source)
    assert __debug__ and sha(r.FIT) == doc["fit"]
    assert published["bindings"]["model"] == p.MODEL
    original = prior.binding(r.PRIOR)
    code = dict(original["code"])
    notes = [
        "equisymbol/article_scale.py",
        "equisymbol/visual_support.py",
        "research/article_scale/collect.py",
        "research/article_scale/test_scale.py",
        "research/article_scale/optimum.py",
        "research/overlap_reading/emit.py",
    ]
    code.update({f: sha(f) for f in notes})
    return dict(
        pages=pin,
        training=doc["fit"],
        code=code,
        policy=r.RULE,
        source=source,
        model=p.MODEL,
        batch=BATCH,
    )


def frozen(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Check frozen feature receipt")
    x = read(OUT)
    assert x["bindings"] == bind(x["bindings"]["pages"])
    assert x["files"] == {k: sha(DIR / k) for k in FILES}
    return x


class Marks:
    """Render each type once, then look up by the equality of its actual ink."""

    def __init__(self, model, types):
        ordered = "".join(sorted(types))
        self.press = BookInput("trained")
        native = p.glyphs(self.press, ordered)
        assert len(native.cells) == len(ordered)
        self.visual = Optics.measure(model, native.cells, {})
        self.types = np.zeros(ord(max(ordered)) + 1, dtype="i4")
        self.types.fill(-1)
        self.types[np.fromiter(map(ord, ordered), "i4")] = np.arange(len(ordered))
        self.executor = model.attention
        self.fingerprint = native.fingerprint
        self.count = len(types)

    def read(self, text):
        rows = self.types[np.frombuffer(text.encode("utf-32-le"), dtype="<u4")]
        if (rows < 0).any():
            raise ValueError("Missing shape")
        return rows

    def forward(self, group):
        sizes = np.asarray([(len(q), len(a)) for q, a in group], np.int32)
        n = sizes.sum(1)
        b = len(group)
        width = int(n.max())
        flat = np.concatenate([x for sample in group for x in sample])
        runs = self.executor.lexicon.group(self.visual.keys[flat], sizes)
        t = int(runs.lengths.max())
        marks = np.zeros((b, width, 2), "i4")
        detail = np.zeros((b, width, 18), "f4")
        off = 0
        for row, (q, a) in enumerate(group):
            m = int(n[row])
            marks[row, :m, 0] = flat[off : off + m]
            marks[row, :m, 1] = runs.owners[off : off + m]
            off += m
            head = self.visual.identities[q]
            page = self.visual.identities[a]
            detail[row, :m] = expected(head, (head[:, None] == page[None, :]).astype("f4"))
        assert off == len(flat)
        device = self.executor.device

        def as_index(z):
            return torch.as_tensor(z.astype("i4", copy=False), device=device, dtype=torch.long)

        index = as_index(marks)
        field = Field(
            as_index(runs.words[:, :t]),
            index[:, :, 1],
            self.visual.rows[index[:, :, 0]],
            torch.as_tensor(detail, device=device),
            as_index(sizes),
        )
        scores, features = observe(self.executor.net, field)
        return features.float().cpu().numpy(), scores.argmax(-1).cpu().numpy()


def groups(encoder, rows, record):
    current = None
    cursor = 0
    for row in rows:
        if current != row["id"]:
            page = encoder.read(row["passage"])
            current = row["id"]
        prompt = encoder.read(row["question"])
        cuts = windows(len(page), len(prompt))
        weights = target(cuts, row["sites"])
        record["starts"].append(cursor)
        record["density"].extend(geometry(cuts))
        record["labels"].extend(weights)
        cursor += len(cuts)
        for a, b in cuts:
            yield prompt, page[a:b]


def extract(encoder, rows, destination=None):
    observations = {k: [] for k in ("starts", "density", "labels")}
    buffer = []
    won = []
    retained = []
    prev = perf_counter()
    count = 0

    def finish(chunk):
        x, site = encoder.forward(chunk)
        assert x.shape == (len(chunk), WIDTH) and np.isfinite(x).all()
        if destination is not None:
            destination.write(x.astype("<f4", copy=False).tobytes())
        else:
            won.extend(site.tolist())
            retained.append(x)
        chunk.clear()

    for pair in groups(encoder, rows, observations):
        buffer.append(pair)
        count += 1
        if len(buffer) == BATCH:
            finish(buffer)
            if count % 8192 == 0:
                print(
                    "fields",
                    count,
                    len(observations["starts"]),
                    round(perf_counter() - prev, 2),
                    flush=True,
                )
    if buffer:
        finish(buffer)
    assert count == len(observations["labels"]) == len(observations["density"])
    return {k: np.asarray(v) for k, v in observations.items()}, won, retained


def replay(model, encoder, rows):
    # Training only. Check exact optical equality, then compare numerical batch effects.
    data, sites, features = extract(encoder, rows)
    flat = np.concatenate(features)
    k = 0
    errors = []
    decisions = []
    for row in rows:
        page = model.open(row["passage"])
        book = Article(page)
        for text, ink in [
            (row["passage"], book.ink),
            (row["question"], Optics.measure(model, p.glyphs(encoder.press, row["question"]).cells, {})),
        ]:
            z = encoder.read(text)
            assert np.array_equal(ink.keys, encoder.visual.keys[z])
            assert torch.equal(ink.rows, encoder.visual.rows[z])
        got = book.score(row["question"])
        chunks = got.scores[False]
        for y, z in zip(chunks, got.data[False], strict=True):
            errors.append(float(abs(z - flat[k]).max()))
            decisions.append(int(y.argmax()) + got.q * y.shape[1] == sites[k])
            k += 1
    assert k == len(sites) and len(data["starts"]) == len(rows)
    return dict(
        questions=len(rows),
        fields=k,
        site_agreement=sum(decisions),
        maximum_feature_drift=max(errors),
        median_feature_drift=float(np.median(errors)),
        optical_rows="exact",
    )


def main(pin):
    _, t = c.setup([OUT, DIR], cpu=False)
    binding = bind(pin)
    known = read(r.OUT)["training"]["kept"]
    rows = list(load_rows(r.FIT, binding["training"]))
    assert len(rows) == known >= 5000 and len(set(row["ordinal"] for row in rows)) == len(rows)
    types = set()
    current = None
    n = 0
    for row in rows:
        n += len(windows(len(row["passage"]), len(row["question"])))
        if row["id"] != current:
            types.update(row["passage"])
            current = row["id"]
        types.update(row["question"])
    print("training", len(rows), n, len(types), flush=True)
    with job(0.77) as owner, torch.inference_mode(), TemporaryDirectory(dir=r.HOME) as tmp:
        assert owner.world == 1
        root = Path(tmp)
        start = energy(owner.gpus)
        model = System.load(p.BOUND, p.MODEL, device=owner.device, capture=False)
        assert model.inventory()["parameters"] == 20_519_132
        measured = Marks(model, types)
        trial = replay(model, measured, rows[:16])
        print("replay", trial, flush=True)
        before = perf_counter()
        with (root / FILES[0]).open("xb") as f:
            table, _, _ = extract(measured, rows, f)
        after = perf_counter()
        stop = energy(owner.gpus)
        assert len(table["starts"]) == len(rows)
        assert len(table["labels"]) == n and (root / FILES[0]).stat().st_size == n * WIDTH * 4
        np.savez(root / FILES[1], **table)
        hashes = {k: sha(root / k) for k in FILES}
        assert bind(pin) == binding
        cost = c.device_cost(t, 5400)
        root.rename(DIR)
        write(
            OUT,
            dict(
                bindings=binding,
                files=hashes,
                questions=known,
                article_types=len(set(d["id"] for d in rows)),
                alphabet=len(types),
                shape_types=len(set(measured.visual.identities.tolist())),
                render=measured.fingerprint,
                fields=n,
                width=WIDTH,
                trial=trial,
                features_seconds=after - before,
                before=start,
                after=stop,
                model=model.inventory(),
                cost=cost,
            ),
        )
        print("terminal", known, n, sha(OUT), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
