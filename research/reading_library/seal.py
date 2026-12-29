"""Check both independent page search releases before scoring the first hit."""

from base64 import b64decode
from zipfile import ZipFile
import sys
import torch
import numpy as np

from equisymbol.document_eye import index as ix, observe
from research.document_eye import evidence as e
from . import study as b, search, patch, fit
from .study import c

ORDER = "ranks.npz"


def load_file(entry, k):
    with np.load(b.file(entry, k), allow_pickle=False) as h:
        return {s: h[s] for s in h.files}


def original(pin):
    old = b.read("patch", pin)
    model = b.read("search", old["reader"])
    assert (
        old["roster"] == model["roster"] and old["queries"] == model["queries"] == b.N
    )
    first = load_file(model, search.SCORES)
    second = load_file(old, patch.SCORES)
    assert set(first) == set(ix.METHODS) and set(second) == {"patch"}
    roster, units = b.collection(model["roster"])
    merged = first | second
    assert all(v.shape == (b.N, b.N) and np.isfinite(v).all() for v in merged.values())
    return old, model, roster, units, merged


def verify(model, old, units, merged):
    docs = list(b.rows(model, search.IMAGES))
    requests = list(b.rows(model, search.QUERIES))
    previous = list(b.rows(old, patch.ROWS))
    index = ix.Index(**load_file(model, search.INDEX))
    fit_record = b.read("fit", model["fit"])
    spec = c.read(b.file(fit_record, fit.MODELS))
    assert spec["reader"] == model["reader"]
    models = {k: ix.Ranker.from_record(d) for k, d in spec["models"].items()}

    def unpack(archive):
        for j, (u, d, r) in enumerate(
            zip(sorted(units, key=lambda v: v["page"]), docs, previous, strict=True)
        ):
            arrays, h = e.load(archive, j)
            assert h == d["digest"] and d["source"] == r["photo"]["source"] == u["sha"]
            assert j == d["page"] == r["photo"]["page"] == u["page"]
            assert arrays["boxes"].shape == (d["n"], 4) and arrays["mark"].shape == (
                d["n"],
                observe.CHANNELS,
            )
            yield arrays["mark"]

    with ZipFile(b.file(model, search.BANK)) as bank:
        assert len(bank.namelist()) == b.N
        recovered = ix.Index.build(unpack(bank))
    for a in ("end", "codes", "offsets"):
        assert np.array_equal(getattr(index, a), getattr(recovered, a))

    pack = load_file(old, patch.INDEX)
    codes = torch.from_numpy(pack["codes"])
    pieces = torch.split(codes, pack["lengths"].tolist())
    assert len(pieces) == b.N
    count = 0
    drift = 0.0
    for i, (r, prior, u) in enumerate(zip(requests, previous, units, strict=True)):
        q = prior["query"]
        assert (
            i == r["index"] == q["index"] and r["question"] == q["question"] == u["ink"]
        )
        marks = b64decode(r["signal"], validate=True)
        assert c.digest(marks) == r["marks"]
        query = np.frombuffer(marks, "<f4").reshape(-1, observe.CHANNELS)
        features, cost = index.features(query)
        assert all(v == r[k] for k, v in cost.items())
        for k, scores in ix.alternatives(features, models).items():
            drift = max(drift, float(np.max(abs(scores - merged[k][i]))))
            assert np.array_equal(ix.rank(scores), ix.rank(merged[k][i]))
        # Independently replay the old patch reduction on a fixed spread of queries.
        mass = np.frombuffer(b64decode(q["signal"], validate=True), "<f4").reshape(
            -1, 16, 16
        )
        assert len(mass) == np.prod(q["shape"]) and np.isfinite(mass).all()
        if i % 64 == 0 or i == b.N - 1:
            replay = patch.patch.solve(torch.from_numpy(mass.copy()), pieces)
            assert (
                replay.scores == tuple(merged["patch"][i])
                and list(replay.path) == q["path"]
            )
            count += 1
    assert drift < 1e-8
    return dict(
        rebuilt_pages=len(docs),
        compact_replays=len(requests),
        patch_replays=count,
        max_score_diff=drift,
    )


def main(pin):
    tick, bound = b.start(
        "seal",
        b.R / "seal.py",
        b.R / "fit.py",
        b.path("fit"),
        b.path("patch"),
        *patch.files(),
    )
    torch.set_num_threads(1)
    old, model, roster, units, scores = original(pin)
    checked = verify(model, old, units, scores)
    positions = {
        k: np.stack([ix.rank(row) for row in v]).astype("<i2")
        for k, v in scores.items()
    }
    positions["exchanged"] = np.roll(positions["full"], -1, axis=0)
    assert all(np.all(np.sort(m, axis=1) == np.arange(b.N)) for m in positions.values())
    files = {ORDER: search.save_arrays(ORDER, **positions)}
    b.publish(
        "seal",
        tick,
        bound,
        verified=checked,
        roster=model["roster"],
        search=old["reader"],
        patch=pin,
        files=files,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
