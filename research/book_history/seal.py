"""Audit every emitted bitmap and certify all comparisons from the dense scores.

This verifier operates on integer ratios of binary64 scores. It sees no subject
names from the reviewed pages and no gold answers. The only question data it
needs are the three recorded optical distributions for each query.
"""

from collections import Counter
from io import BytesIO
from zipfile import ZipFile
import sys
import numpy as np
from PIL import Image
from radial.stream_routing import orient
from radial.stream_folio import Glyph, Folio
from equisymbol.document_eye import history as m, plate_index as scan
from . import directory as catalog, study as h, emit
from .study import c, ed


def verify_page(objects, packet, record, pic):
    assert set(objects) == set(packet["sha256"])
    assert all(c.digest(blob) == packet["sha256"][k] for k, blob in objects.items())
    assert m.pages.identity(pic) == record["raster"]
    turn = record["turns"]
    upright = orient(pic, turn)
    keys = ["history.eqg", "history.png"]
    cells = []
    n_labels = 0
    for j, item in enumerate(record["items"]):
        cut = orient(pic.crop(item["box"]), turn)
        tile = Glyph.from_image(cut)
        assert tile.digest == item["sha"]
        cells.append(tile)
        name = f"drawing-{j}.png"
        with Image.open(BytesIO(objects[name])) as image:
            assert Glyph.from_image(image) == tile
        keys.append(name)
        if item["strip"] is not None:
            name = f"label-{j}.png"
            with Image.open(BytesIO(objects[name])) as image:
                assert Glyph.from_image(image) == Glyph.from_image(
                    upright.crop(item["strip"])
                )
            n_labels += 1
            keys.append(name)
    assert set(objects) == set(keys) and cells
    stream = Folio(tuple(cells))
    assert stream.fingerprint == record["key"]
    payload = m.Carrier.receive(m.lexicon(), objects["history.eqg"])
    assert payload.ink == stream and payload.corrections == 0
    with Image.open(BytesIO(objects["history.png"])) as image:
        assert m.print_run.recover(image, packet["boxes"]) == stream
    return dict(
        drawings=len(cells),
        captions=n_labels,
        unassigned=len(payload.unidentified),
        pixels=sum(t.width * t.height for t in cells),
    )


def physical(index, record, ref):
    files = set()
    tally = Counter()
    with ZipFile(h.file(record, emit.IMAGES)) as stream:
        for k in h.BOOKS:
            with scan.opened(ed.book(k)) as doc:
                for code, item in ref.items():
                    book, s = code.split("/")
                    if book != k:
                        continue
                    page = int(s)
                    metadata = index.by_id[k, page]["record"]
                    pic = scan.picture(doc, page)
                    raw = {
                        name: stream.read(code + "/" + name) for name in item["sha256"]
                    }
                    files.update(code + "/" + name for name in raw)
                    tally.update(verify_page(raw, item, metadata, pic))
                    tally.update(plates=1)
        assert files == set(stream.namelist()) and len(files) == len(stream.namelist())
    assert tally["plates"] == len(ref)
    return dict(tally)


def lift(seq):
    cells = [float(x).as_integer_ratio() for x in seq]
    scale = max((d for _, d in cells), default=1)
    return scale, [n * (scale // d) for n, d in cells]


def exact_data(index, dense, mode, symbols):
    directory = index.layers[mode]
    shape = (len(directory.pages), len(index.names))
    assert dense.shape == shape and np.isfinite(dense).all() and dense.min() >= 0
    assert np.max(np.abs(dense.sum(axis=1) - 1)) < 1e-11
    counts = {k: i for i, k in enumerate(index.names)}
    for key, vector in zip(directory.pages, dense, strict=True):
        record = index.by_id[key][mode]
        keep = np.array([counts[n] for n in record["probability"]])
        assert (vector[keep] == np.array(list(record["probability"].values()))).all()
        rest = vector.copy()
        rest[keep] = -1
        assert rest.max() == record["ceiling"] and rest.max() <= vector[keep].min()
    features = {
        name: lift(dense[:, counts[name]]) for name in sorted(symbols) if name in counts
    }
    return features


def exact_rank(search, features, request, answers, book, mode):
    """Verify both dense against bounds and winner against the full search."""
    q = request["weights"]
    scale, _, lo, hi = search.bounds(q)
    unit, values = lift(q.values())
    exposure = max((features[k][0] for k in q if k in features), default=1)
    dense = [0] * len(lo)
    for mark, w in zip(q, values, strict=True):
        if mark not in features:
            continue
        d, entries = features[mark]
        factor = w * (exposure // d)
        dense = [x + factor * y for x, y in zip(dense, entries, strict=True)]
    den = unit * exposure
    assert all(
        a * den <= p * scale <= b * den for a, p, b in zip(lo, dense, hi, strict=True)
    )
    counts = Counter(intervals=len(lo))
    for scope in emit.SCOPES:
        k = emit.scope(scope, book)
        observed = answers[scope + "_" + mode]
        result = search.rank(request, k)
        assert result == {j: v for j, v in observed.items() if j != "packet"}
        if observed["status"] == "ready":
            picked = observed["answer"]
            key = picked["edition"], picked["page"]
            assert observed["packet"] == f"{key[0]}/{key[1]}"
            assert k is None or key[0] == k
            i = search.pages.index(key)
            assert dense[i] * search.labels > sum(values) * exposure
            assert all(
                dense[j] < dense[i]
                for j, (owner, n) in enumerate(search.pages)
                if (k is None or owner == k) and j != i
            )
            counts.update(unique=1)
        else:
            assert "packet" not in observed and observed["answer"] is None
        counts.update(results=1)
    return counts


def main(pin):
    tick, bind = h.begin(
        "seal",
        h.path("emit"),
        h.R / "seal.py",
        h.R / "emit.py",
        h.S / "plate_index.py",
        h.S / "history.py",
        "radial/stream_routing.py",
        h.V / "print_run.py",
    )
    record = h.read("emit", pin)
    d, index = catalog.get(record["directory"])
    calls = list(c.consume(h.W / emit.LEDGER, record["files"][emit.LEDGER]))
    packets = c.read(h.file(record, "packets.json"))
    scores = np.load(h.file(d, catalog.SCORES), mmap_mode="r", allow_pickle=False)
    assert scores.shape[1] == 2 and scores.dtype == np.float64
    weights = set()
    used = set()
    for j, entry in enumerate(calls):
        assert entry["i"] == j and set(entry["responses"]) == set(emit.STAGES)
        for row in entry["responses"].values():
            weights.update(row["question"]["weights"])
            used.update(
                item["packet"]
                for item in row["selections"].values()
                if "packet" in item
            )
    assert used == set(packets) and len(used) == record["different_packets"]
    tally = Counter()
    for i, mode in enumerate(emit.MODES):
        search = index.layers[mode]
        features = exact_data(index, scores[:, i, :], mode, weights)
        for entry in calls:
            for r in entry["responses"].values():
                tally.update(
                    exact_rank(
                        search,
                        features,
                        r["question"],
                        r["selections"],
                        entry["edition"],
                        mode,
                    )
                )
        print(mode, dict(tally), flush=True)
    assert tally["results"] == record["logical"] and tally["unique"] == record["issued"]
    pixels = physical(index, record, packets)
    h.publish(
        "seal",
        tick,
        bind,
        emit=pin,
        physical=pixels,
        checks=dict(tally),
        weights=len(weights),
        measures=list(emit.MODES),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
