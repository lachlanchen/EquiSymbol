"""Observe five readers once on each anonymous picture, before opening the targets."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo

import cv2
import torch
from safetensors.torch import load_file
import numpy as np
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import ink, fovea, subject, subject_role
from research.visible_subject import emit as prior
from . import fit, source, study as s
from .study import c, old

TRACES = s.W / "readings"
FILES = ("observations.jsonl.gz", "cuts.zip", "scores.f32")


def bind(pins):
    stages = dict(zip(s.FITS, pins, strict=True))
    b = s.bind(
        Path(__file__).relative_to(Path.cwd()),
        old.R / "emit.py",
        old.R / "atlas.py",
        s.M / "visible_subject.py",
        "equisymbol/visible_reply.py",
    )
    fitted = {}
    for name, pin in stages.items():
        f, links = s.read(name, pin)
        assert f["steps"] == fit.STEPS and f["presentations"] == 589824
        b.update(links)
        b[str(s.weight(name))] = f["weights"]
        b[str(s.A / (name + ".jsonl.gz"))] = f["updates"]
        fitted[name] = f
    assert len({(r["order"], r["trial"], r["train"]) for r in fitted.values()}) == 1
    assert fitted["global"]["initial"] == fitted["group"]["initial"]
    plant, _ = s.read("train", fitted["local"]["train"])
    panel, links = s.read("source", plant["source"])
    b.update(links)
    previous = c.read(old.path("fit"), s.PINS[str(old.path("fit"))])
    base = c.read(prior.PREVIOUS, prior.PREVIOUS_SHA)
    b[str(prior.PREVIOUS)] = prior.PREVIOUS_SHA
    b[str(prior.fit.WEIGHTS)] = previous["weights"]
    # Original previous weights are checked privately by the optical loader.
    assert c.sha(subject.ROOT / "point.safetensors") == base["weights"]
    assert previous["alphabet"] == s.PINS[str(old.path("alphabet"))]
    c.verify(b)
    return b, panel, fitted, previous, plant["source"]


def restore(fitted, previous):
    start = perf_counter()
    orig = prior.detectors(previous)
    readers = {"point": orig["joint"], "previous": orig["previous"]}
    vocabulary = readers["point"].alphabet
    assert readers["previous"].alphabet is vocabulary
    for name, f in fitted.items():
        state = load_file(c.check(s.weight(name), f["weights"]))
        assert fit.bytes_digest(state) == f["final"]
        net = subject_role.network(name).eval().requires_grad_(False)
        net.load_state_dict(state, strict=True)
        readers[name] = subject.Locator(net, vocabulary)
    lexicon()
    atlas = c.read(old.path("alphabet"), s.PINS[str(old.path("alphabet"))])
    assert c.sha(prior.atlas.CACHE) == atlas["file"]
    assert set(readers) == set(s.READERS)
    return readers, dict(
        seconds=perf_counter() - start,
        alphabet=dict(
            names=len(set(vocabulary.names)),
            entries=len(vocabulary.names),
            aliases=len(vocabulary.aliases),
            bytes=prior.atlas.CACHE.stat().st_size,
            sha256=atlas["file"],
        ),
        parameters={
            name: sum(p.numel() for p in r.network.parameters())
            for name, r in readers.items()
        },
    )


def order(i):
    k = i % len(s.READERS)
    names = s.READERS[k:] + s.READERS[:k]
    return names if (i // len(names)) % 2 == 0 else names[::-1]


def records(panel):
    pins = panel["files"]
    photos = c.check(source.FRAMES / "requests.zip", pins["requests.zip"])
    docs = list(c.consume(source.FRAMES / "input.jsonl.gz", pins["input.jsonl.gz"]))
    assert len(docs) == len({r["id"] for r in docs}) == panel["pictures"]
    assert docs == sorted(docs, key=lambda r: r["id"])
    with ZipFile(photos) as z:
        assert len(z.namelist()) == len(docs)
        for row in docs:
            raw = z.read(row["png"] + ".png")
            assert s.key(c.digest(raw)) == row["id"] and c.digest(raw) == row["png"]
            image = ink.photo(raw)
            assert ink.visual_hash(image) == row["rgb"] and set(row) == {
                "id",
                "png",
                "rgb",
            }
            yield row, raw, image


class Cuts:
    def __init__(self, z):
        self.z = z
        self.seen = set()

    def add(self, raw):
        if raw is None:
            return None
        key = c.digest(raw)
        if key not in self.seen:
            self.z.writestr(ZipInfo(key + ".eqg"), raw)
            self.seen.add(key)
        return key


def pack(pair, scores):
    logits, centres = pair
    n = logits.numel()
    assert logits.shape == (1, n) and centres.shape == (1, n - 1, 2)
    assert logits.dtype == centres.dtype == torch.float32
    x = np.empty(3 * n - 2, dtype="<f4")
    x[:n] = logits[0].numpy()
    x[n:] = centres.flatten().numpy()
    offset = scores.tell()
    scores.write(x.tobytes())
    return dict(offset=offset, count=n, digest=c.digest(x.tobytes()))


@torch.inference_mode()
def read(locator, raw, put, scores):
    archive = []
    listener = locator.network.register_forward_hook(
        lambda layer, args, output: archive.append(output)
    )
    try:
        start = perf_counter()
        image = ink.photo(raw)
        view = perf_counter()
        try:
            point = locator.read(image)
        except ValueError as exc:
            if str(exc) != "Point outside photograph" or len(archive) != 1:
                raise
            # A displacement beyond the matching window may still show ink.
            (where,) = fovea.decode(*archive[0])
            box, crop = fovea.extract(image, where.x, where.y)
            point = subject.Point(where, box, crop, None)
        mark = perf_counter()
        name = point.match.title if point.match else None
        cut = Carrier.make(lexicon(), point.stream).payload if point.stream else None
        done = perf_counter()
    finally:
        listener.remove()
    if point.where is None:
        raise ValueError("Unsupported source geometry")
    (pair,) = archive
    status = "identified" if name is not None else "unread" if cut else "absent"
    return dict(
        point=point.record(),
        name=name,
        stop=status,
        packet=put(cut),
        log=pack(pair, scores),
        timing=dict(
            whole=done - start,
            decode=view - start,
            locate=mark - view,
            encode=done - mark,
        ),
    )


def experiment(path, panel, readers):
    start = perf_counter()
    a, z, log = [path / p for p in FILES]
    raw_times = {key: [] for key in readers}
    with ZipFile(z, "x", allowZip64=True) as out, log.open("xb") as scores:
        archive = Cuts(out)

        def rows():
            for i, (row, raw, _) in enumerate(records(panel)):
                arms = {k: read(readers[k], raw, archive.add, scores) for k in order(i)}
                for k, r in arms.items():
                    raw_times[k].append(r["timing"])
                if i == 0 or (i + 1) % 100 == 0:
                    print(
                        "read",
                        i + 1,
                        "of",
                        panel["pictures"],
                        round(perf_counter() - start, 1),
                        flush=True,
                    )
                yield {**row, "arms": arms}

        c.rows(a, rows())
    timing = {}
    for k, values in raw_times.items():
        # Omit only the first trip through the network from warm times.
        assert len(values) == panel["pictures"]
        timing[k] = {}
        for field in values[0]:
            q = np.array([r[field] for r in values])
            timing[k][field] = dict(
                n=len(q) - 1,
                first=float(q[0]),
                median=float(np.median(q[1:])),
                p95=float(np.percentile(q[1:], 95)),
                total=float(q.sum()),
            )
    return dict(
        pictures=panel["pictures"],
        observations=sum(map(len, raw_times.values())),
        cuts=len(archive.seen),
        timing=timing,
        files={f: c.sha(path / f) for f in FILES},
    )


def main(*pins):
    t = s.begin("emit")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    b, panel, fitted, previous, address = bind(pins)
    if TRACES.exists():
        raise FileExistsError(TRACES)
    readers, load = restore(fitted, previous)
    with TemporaryDirectory(dir=s.W) as folder:
        data = experiment(Path(folder), panel, readers)
        Path(folder).rename(TRACES)
    s.publish(
        "emit",
        t,
        b,
        source=address,
        fit=dict(zip(s.FITS, pins, strict=True)),
        load=load,
        **data,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
