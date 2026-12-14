"""Only page pixels enter the detectors. Export even the subthreshold votes for failure analysis."""

from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import sys
from time import perf_counter
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo
import numpy as np
from PIL import Image
import torch

from radial import stream_regions as regions
from radial.stream_exchange import dumps, loads
from radial.stream_inline import extract, in_order
from research import train_stream_neighbors as fit
from research import stream_regions_material as english
from research import reserve_stream_neighbors as panel
from research import prepare_stream_open_print as previous
from research.stream_legend import sha, write, read
from research.stream_mixed_material import language
from research.stream_exam_kit import save_rows

HERE = "research/emit_stream_neighbors.py"
BOOK = "f012a3d666f518c4b5bdb93c17648edb81fe969b54cfcc320fb852b0ef8b8b05"
FOLDER = fit.HERE / "emissions"
OUT = fit.PUBLIC / "freeze.json"
RECORDS = "responses.jsonl.gz"
BLOBS = "images.zip"
SITES = "votes.bin"
CONDITIONS = ("parent", *fit.data.ARMS)
BOUND = (
    HERE,
    "radial/stream_regions.py",
    "radial/stream_print.py",
    "radial/stream_inline.py",
    "radial/stream_exchange.py",
    "radial/stream_tape.py",
    "radial/stream_folio.py",
    "radial/stream_actions.py",
    "radial/stream_factor_code.py",
    "research/stream_mixed_material.py",
    "research/stream_regions_material.py",
    "models/glyph-stream/bytes.json",
    "models/glyph-stream/tiles/manifest.json",
)


def bindings(pins):
    models = fit.check_models(*pins)
    english.verify(BOOK)
    prior = previous.roster(panel.OPEN)
    return dict(
        controls=dict(english=BOOK, previous=panel.OPEN, old_pages=len(prior["images"])),
        fresh=fit.PRIOR,
        fits=models,
        parent=fit.data.VOTES,
        pins=list(pins),
        threshold=read(fit.data.CALIBRATION)["levels"]["regions"],
        code={p: sha(p) for p in BOUND},
    )


def pictures():
    for collection, iterator in [
        ("fresh", panel.pictures(fit.PRIOR)),
        ("previous", previous.images(panel.OPEN)),
    ]:
        for i, (key, pic) in enumerate(iterator):
            with Image.open(BytesIO(pic)) as f:
                yield collection, i, key, f.copy()
    for key, pic in english.inputs(BOOK):
        yield "english", key["id"], key["source"], pic


class Instrument(regions.Regions):
    """Observe inputs to pooling and to duplicate suppression without changing either."""

    def block(self, raw):
        detail = self.entries[0]
        self.entries = self.entries[1:]
        u, v, h, w = detail
        assert (h, w) == raw.shape
        pool = regions.consensus
        dedup = regions.suppress

        def observe(xy, box, strength, hard, **opts):
            self.raw_votes.append(
                np.concatenate([xy + [u, v], box + [u, v, u, v], strength[:, None]], 1).astype("<f4")
            )
            return pool(xy, box, strength, hard, **opts)

        def collect(proposals, *args, **kwargs):
            for a in proposals:
                x, y, r, b = a.box
                self.before.append(
                    [int(x + u), int(y + v), int(r + u), int(b + v), float(a.probability)]
                )
            return dedup(proposals, *args, **kwargs)

        with patch.object(regions, "consensus", observe), patch.object(regions, "suppress", collect):
            return super().block(raw)

    def collect(self, picture):
        w, h = picture.size
        tile = regions.TILE
        pad = regions.BORDER
        self.entries = [
            (
                max(0, x - pad),
                max(0, y - pad),
                min(h, y + tile + pad) - max(0, y - pad),
                min(w, x + tile + pad) - max(0, x - pad),
            )
            for y in range(0, h, tile)
            for x in range(0, w, tile)
        ]
        self.raw_votes = []
        self.before = []
        proposals = self.propose(picture)
        assert not self.entries
        sites = np.concatenate(self.raw_votes) if self.raw_votes else np.empty((0, 7), dtype="<f4")
        return proposals, sites, self.before


def archive(arm, image, joint, tapes, raw, seen, probe):
    start = perf_counter()
    candidates, sites, before = arm.collect(image)
    elapsed = perf_counter() - start
    assert sites.dtype == "<f4" and sites.shape[1] == 7 and np.isfinite(sites).all()
    if probe:
        assert candidates == regions.Regions(arm.net, arm.threshold).propose(image)
    where = raw.tell()
    raw.write(sites.tobytes())
    accepted = [m for m in candidates if m.probability >= arm.threshold]
    cells = extract(image, accepted)
    marks = [m for line in in_order(accepted) for m in line]
    items = []
    digest = None
    anonymous = 0
    if marks:
        raw_ink = dumps(joint.encode(cells))
        digest = sha256(raw_ink).hexdigest()
        if digest not in seen:
            tapes.writestr(ZipInfo(digest), raw_ink)
            seen.add(digest)
        reply = joint.read(loads(raw_ink, joint))
        assert reply.cells.fingerprint == cells.fingerprint and not any(a or b for a, b in reply.errors)
        anonymous = len(reply.objects)
        for g, m in zip(reply.cells.cells, marks, strict=True):
            assert g.rgba == image.crop(m.box).convert("RGBA").tobytes()
            items.append(dict(**asdict(m), rgba=g.digest))
    return dict(
        elapsed=elapsed,
        mark_count=len(marks),
        images=anonymous,
        marks=items,
        tape=digest,
        votes=[where, len(sites)],
        pooled=before,
        proposed=[[*m.box, m.probability] for m in candidates],
    )


def restore(bind, device):
    models = {"parent": fit.data.PARENT}
    models.update({n: fit.paths(n)[1] for n in fit.data.ARMS})
    return {
        n: Instrument.load(
            p,
            expected=fit.data.VOTES if n == "parent" else bind["fits"][n]["weights"],
            threshold=bind["threshold"],
            device=device,
        )
        for n, p in models.items()
    }


def emit(bind, device, dest, start):
    models = restore(bind, device)
    _, joint = language()
    seen = set()
    n = {}
    seconds = {k: 0.0 for k in CONDITIONS}
    with ZipFile(dest / BLOBS, "w") as tapes, (dest / SITES).open("wb") as raw:

        def items():
            total = 0
            for collection, i, key, image in pictures():
                mode = total % 3
                order = CONDITIONS[mode:] + CONDITIONS[:mode]
                assert i == n.get(collection, 0)
                n[collection] = i + 1
                result = {}
                for k in order:
                    a = archive(models[k], image, joint, tapes, raw, seen, i == 0)
                    result[k] = a
                    seconds[k] += a["elapsed"]
                yield dict(collection=collection, id=i, key=key, size=image.size, arms=result)
                total += 1
                if total % 100 == 0:
                    print(total, collection, i, round(perf_counter() - start, 3), flush=True)

        digest = save_rows(dest / RECORDS, items())
    assert n == dict(
        fresh=len(read(panel.OUT)["keys"]),
        previous=bind["controls"]["old_pages"],
        english=read(english.MANIFEST)["total"],
    )
    assert sha(dest / RECORDS) == digest
    return dict(
        counts=n,
        unique_outputs=len(seen),
        detection_seconds=seconds,
        files={name: sha(dest / name) for name in (RECORDS, BLOBS, SITES)},
    )


def validate(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("supply output digest")
    f = read(OUT)
    assert f["bindings"] == bindings(f["bindings"]["pins"])
    assert set(f["files"]) == {BLOBS, SITES, RECORDS}
    for k, h in f["files"].items():
        assert sha(FOLDER / k) == h
    return f


def main(*pins):
    start = perf_counter()
    fit.admit()
    assert not FOLDER.exists() and not OUT.exists()
    with fit.job(0.36) as owner, TemporaryDirectory(dir=fit.HERE) as d:
        before = fit.energy(owner.gpus)
        bind = bindings(pins)
        result = emit(bind, owner.device, Path(d), start)
        torch.cuda.synchronize()
        cost = fit.resources(start)
        assert cost["reserved"] <= 10 * 2**30 and cost["swap"] == 0
        assert {k: sha(k) for k in BOUND} == bind["code"]
        Path(d).rename(FOLDER)
        write(
            OUT, dict(bindings=bind, measurements=cost, board=[before, fit.energy(owner.gpus)], **result)
        )
        print(sha(OUT), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
