"""Freeze class probabilities, anonymous examples and untouched crops before any annotation join."""

from __future__ import annotations
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import io
import sys
import time
from zipfile import ZipFile, ZIP_STORED

import numpy as np

from radial.stream_folio import Folio
from radial.stream_locator import Spot, order, route, surface
from radial.stream_clay_context import (
    K,
    images,
    kernel,
    evaluate,
    representatives,
    incoming,
    probabilities,
    chains,
    normal,
    exchange,
    restore,
)
from research.check_stream_locator import guard
from research.stream_tablets import pictures
from research.stream_clay_order import LOCAL, STUDY, PIN, sha, write, ready, verified
from research.train_stream_clay_order import ADMIT, FIT, BANK, X, code, collect
from research.emit_stream_inline import cpu, receipt

FREEZE = STUDY / "freeze.json"
PUBLIC = STUDY / "result.json"
STREAM = LOCAL / "responses.zip"
MODES = ("eye", "context", "exchange", "reverse", "undirected", "nearest", "frequent")


def sources():
    return {
        name: sha(name)
        for name in (
            "research/emit_stream_clay_order.py",
            "research/check_stream_locator.py",
            "research/stream_clay_order.py",
            "research/stream_tablets.py",
            "radial/stream_symbols.py",
            "radial/stream_folio.py",
            "radial/stream_factor_code.py",
            "radial/stream_clay_context.py",
            "radial/stream_locator.py",
        )
    }


@dataclass
class Record:
    identity: str
    original: Folio
    accepted: bool
    positions: np.ndarray
    laws: dict
    messages: np.ndarray


def observed(photo, raw, cut):
    raw_boxes = [Spot(tuple(z["box"]), z["score"]) for z in raw["rects"]]
    positions = defaultdict(deque)
    for i, r in enumerate(raw_boxes):
        if r.score >= cut:
            positions[(r.box, r.score)].append(i)
    spots = order(raw_boxes, cut)
    # Restore detector order for tied overlap assignments. Optical line order is only for recognition.
    original_ids = np.asarray([positions[s.box, s.score].popleft() for s in spots], np.int64)
    assert not any(positions.values()) and len(set(original_ids)) == len(spots)
    folio = surface(photo, spots)
    for cell in folio.cells:
        assert cell.text is None and cell.suggested is None
        assert cell.rgba == photo.crop(cell.box).convert("RGBA").tobytes()
    return folio, route(spots, cut), original_ids


def one_hot(x):
    return np.eye(K, dtype=float)[x]


def unit(f):
    a = np.asarray(f, np.float64)
    lengths = np.linalg.norm(a, axis=1, keepdims=True)
    if (lengths <= 0).any() or not np.isfinite(a).all():
        raise ValueError("Bad image feature")
    return a / lengths


def nearest(features, table, labels):
    nn = []
    for i in range(0, len(features), 128):
        ix = (unit(features[i : i + 128]) @ table.T).argmax(axis=1)
        nn.extend(labels[ix])
    return np.asarray(nn, dtype=np.int64)


class Study:
    def __init__(self, pin):
        fit = verified(FIT, pin)
        check = verified(ADMIT, fit["input"])
        assert code() == check["code"] == fit["code"] and fit["updates"] == 3072
        assert fit["source"] == check["source"] and sha(X) == fit["features"]
        matrix = ready(fit["source"]).astype(np.float64)
        with np.load(X, allow_pickle=False) as f:
            labels, features = f["labels"], f["features"]
        train = collect("fit")
        assert np.array_equal(train[1], labels)
        self.visits = np.bincount(labels, minlength=K)
        self.labels = labels
        self.table = unit(features)
        self.model = model = restore(BANK, fit["model"]["bank"])
        assert np.array_equal(kernel(matrix) ** model.power, model.pair)
        self.sym = kernel((matrix + matrix.T) * 0.5) ** model.power
        choices = representatives(labels, features)
        assert set(choices) == set(model.gallery)
        self.training = {k: train[0][j].anonymous() for k, j in choices.items()}
        assert model.gallery == self.training and np.array_equal(model.active, self.visits > 0)
        self.seconds = Counter()
        self.fit = fit

    def apply(self, identity, folio, accepted, positions):
        t = time.perf_counter()
        reader = self.model
        starts = chains(folio.cells)
        z, v = evaluate(reader.net, *images(folio.cells))
        eye = probabilities(z, reader.active, reader.temp)
        self.seconds["eyes"] += time.perf_counter() - t
        t = time.perf_counter()
        message = incoming(eye, starts, reader.pair)
        pair = normal(eye * message)
        self.seconds["context"] += time.perf_counter() - t
        t = time.perf_counter()
        laws = dict(
            eye=eye,
            context=pair,
            reverse=normal(eye * incoming(eye, starts, reader.pair.T)),
            undirected=normal(eye * incoming(eye, starts, self.sym)),
            nearest=one_hot(nearest(v, self.table, self.labels)),
            frequent=one_hot(np.full(len(folio), self.visits.argmax(), dtype=np.int64)),
        )
        self.seconds["controls"] += time.perf_counter() - t
        return Record(identity, folio, bool(accepted), positions, laws, message)

    def swap(self, rows):
        t = time.perf_counter()
        donor = exchange([r.laws["eye"] for r in rows], [r.messages for r in rows])
        for r, z in zip(rows, donor, strict=True):
            r.laws["exchange"] = z
            assert set(r.laws) == set(MODES)
            assert all(
                np.isfinite(v).all() and not v[:, ~self.model.active].any() for v in r.laws.values()
            )
        self.seconds["controls"] += time.perf_counter() - t


def serial(z):
    stream = io.BytesIO()
    np.save(stream, z, allow_pickle=False)
    return stream.getvalue()


def array(f, path):
    return np.load(io.BytesIO(f.read(path)), allow_pickle=False)


def carry(put, stem, folio):
    panels = list(folio.pages(columns=8, limit=128))
    for j, p in enumerate(panels):
        put(stem + str(j) + ".png", p)
    assert Folio.join(panels) == folio.strip_labels()
    return len(panels)


def recover(f, stem, n):
    return Folio.join([f.read(stem + str(j) + ".png") for j in range(n)])


def save(f, i, row, study):
    put = f.writestr
    base = str(i) + "/"
    n = carry(put, base + "photo/", row.original)
    loc = np.asarray([list(g.box) + [g.line] for g in row.original.cells], np.int64).reshape(-1, 5)
    put(base + "positions.npy", serial(np.column_stack([loc, row.positions])))
    counts = []
    for k in MODES:
        reading = study.model.emit(row.original, row.laws[k])
        stem = base + k + "/"
        put(stem + "law.npy", serial(row.laws[k]))
        put(stem + "labels.bin", reading.packet)
        counts.append(carry(put, stem, reading.examples))
        assert all(
            g == study.training[y - 1]
            for g, y in zip(reading.examples.cells, reading.classes, strict=True)
        )
    put(base + "frames.npy", serial(np.array([n] + counts, np.int64)))
    return sum(counts) + n


def load_record(f, i, identity, folio, accepted, positions, study):
    base = str(i) + "/"
    loc = array(f, base + "positions.npy")
    assert np.array_equal(loc[:, 5], positions)
    assert loc[:, :5].tolist() == [list(g.box) + [g.line] for g in folio.cells]
    frames = array(f, base + "frames.npy")
    assert recover(f, base + "photo/", frames[0]) == folio.strip_labels()
    laws = {}
    for k, count in zip(MODES, frames[1:], strict=True):
        stem = base + k + "/"
        law = array(f, stem + "law.npy")
        predicted = study.model.emit(folio, law)
        assert f.read(stem + "labels.bin") == predicted.packet
        out = recover(f, stem, count)
        assert out == predicted.examples
        assert all(g == study.training[y - 1] for g, y in zip(out.cells, predicted.classes, strict=True))
        laws[k] = law
    return Record(identity, folio, accepted, positions, laws, None)


def load_or_predict(study, locator, archive=None):
    _, _, top, raws = guard(locator)
    cut = top["threshold"]
    rows = []
    for i, ((name, im), d) in enumerate(zip(pictures("test", PIN), raws[top["name"]], strict=True)):
        assert name == d["name"] and tuple(d["size"]) == im.size
        args = (name, *observed(im, d, cut))
        if archive is None:
            rows.append(study.apply(*args))
        else:
            rows.append(load_record(archive, i, *args, study))
    if len(rows) != 30 or len({x.identity for x in rows}) != 30:
        raise ValueError("Incomplete release")
    if archive is None:
        study.swap(rows)
    return rows, top


def run(fit, locator):
    since = time.perf_counter()
    c = cpu()
    if FREEZE.exists() or STREAM.exists():
        raise FileExistsError("Destination occupied")
    fixed = sources()
    study = Study(fit)
    rows, top = load_or_predict(study, locator)
    n = sum(len(x.original) for x in rows)
    t = time.perf_counter()
    with ZipFile(STREAM, "x", compression=ZIP_STORED) as f:
        panels = sum(save(f, i, row, study) for i, row in enumerate(rows))
    writing = time.perf_counter() - t
    assert sources() == fixed and sha(FIT) == fit
    write(
        FREEZE,
        dict(
            fit=fit,
            locator=locator,
            detector=top["name"],
            sha256=sha(STREAM),
            modes=MODES,
            photos=len(rows),
            spots=n,
            accepted=sum(r.accepted for r in rows),
            pages=panels,
            seconds=study.seconds,
            writing=writing,
            source=fixed,
            resources=receipt(c, since),
        ),
    )
    print(sha(FREEZE), top["name"], n, panels, study.seconds, writing)


def sealed(pin):
    release = verified(FREEZE, pin)
    assert release["source"] == sources() and release["sha256"] == sha(STREAM)
    assert release["modes"] == list(MODES)
    study = Study(release["fit"])
    with ZipFile(STREAM) as f:
        assert len(f.namelist()) == len(set(f.namelist()))
        rows, top = load_or_predict(study, release["locator"], f)
    assert release["detector"] == top["name"]
    assert release["photos"] == len(rows) and release["spots"] == sum(len(x.original) for x in rows)
    return study, rows, release


if __name__ == "__main__":
    run(*sys.argv[1:])
