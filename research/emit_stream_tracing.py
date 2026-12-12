"""Emit both views from a rubbing. Never open a held drawing or text label."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np

from radial.stream_actions import Alphabet, Spellings
from radial.stream_raster import Tiles
from radial.stream_codec import StreamCodec
from radial.stream_folio import Folio
from radial.stream_tracing import Tracer, read_pixels, visual
from radial.stream_tape import Joint
from radial.stream_exchange import dumps, loads
from research.stream_legend import ASSETS
from research.stream_bone_pairs import (
    LOCAL,
    PUBLIC,
    exchange,
    panel,
    take,
    arrays,
    sha,
    write,
    verify,
    cpu,
    receipt,
)
from research.train_stream_tracing import ADMIT, FIT, bindings, select_field, threshold, choose, STEPS

PANELS = ("heji", "huadong")
FREEZE = PUBLIC / "freeze.json"
BATCH = 128


def paths():
    return {
        str(p): sha(p)
        for p in [
            Path(__file__).relative_to(Path.cwd()),
            "radial/stream_tape.py",
            "radial/stream_actions.py",
            "radial/stream_codec.py",
            "radial/stream_exchange.py",
            "radial/stream_factor_code.py",
            ASSETS / "bytes.json",
            ASSETS / "tiles/manifest.json",
            ASSETS / "tiles/palette.bin",
        ]
    }


def admitted(pin):
    fit = verify(FIT, pin)
    data = verify(ADMIT, fit["input"])
    assert data["code"] == fit["code"] == bindings() and fit["source"] == data["source"]
    assert fit["updates"] == STEPS and fit["chosen"] == fit["validation"][choose(fit["validation"])]
    return fit, data["thresholds"]["choice"]


def banks():
    alphabet = Spellings(Tiles.load())
    return {
        "native": Joint(Alphabet.native(alphabet, StreamCodec.load(ASSETS / "bytes.json"))),
        "partner": Joint(Alphabet.qwen(alphabet)),
    }


def stamp(f):
    return sha256(f.tobytes()).hexdigest()


def gallery(photos):
    # Equal blocks of sixteen pixels. Area resizing and mean removal commute here.
    a = photos.reshape(-1, 16, 4, 16, 4).mean((2, 4))
    a = a.reshape(len(a), 256)
    a -= a.mean(1, keepdims=True)
    return a / np.maximum(1e-15, np.linalg.norm(a, axis=1, keepdims=True))


def nearest(fit, photo):
    table = np.ascontiguousarray(fit.T)
    return np.concatenate(
        [(gallery(photo[i : i + BATCH]) @ table).argmax(1) for i in range(0, len(photo), BATCH)]
    )


def payload(writer, stem, alphabet, stream):
    packets = {}
    for key, joint in alphabet.items():
        blob = dumps(joint.encode(stream))
        assert joint.read(loads(blob, joint)).cells == stream.strip_labels()
        writer.writestr(stem + key + ".eqg", blob)
        packets[key] = len(blob)
    frames = list(stream.pages(columns=16, limit=128))
    assert len(frames) == 1 and Folio.read(frames[0]) == stream.strip_labels()
    writer.writestr(stem + "page.png", frames[0])
    packets["page"] = len(frames[0])
    return packets


def examine(f, stem, alphabet, stream):
    want = stream.strip_labels()
    assert Folio.read(f.read(stem + "page.png")) == want
    for k, joint in alphabet.items():
        result = joint.read(loads(f.read(stem + k + ".eqg"), joint))
        assert result.cells == want and len(result.objects) == len(want)


def holdout(x, split, alphabet, engine, method, index, renders, rows):
    note = Counter()
    raw = LOCAL / (split + "-image.zip")
    arraysfile = LOCAL / (split + "-image.npz")
    assert not raw.exists() and not arraysfile.exists()
    logits = []
    masks = []
    volume = Counter()
    started = time.perf_counter()
    with ZipFile(raw, "x") as f:
        for i in range(0, len(x), BATCH):
            t = time.perf_counter()
            cells = read_pixels(x[i : i + BATCH])
            offer = engine(cells)
            # Recover the exact mask from the output. Stored margins cannot silently repair an answer.
            mask = np.stack([np.asarray(g.original().convert("L")) == 0 for g in offer.output.cells])
            assert np.array_equal(mask, offer.logits >= np.log(engine.cutoff / (1 - engine.cutoff)))
            logits.append(offer.logits)
            masks.append(mask)
            note["writer"] += time.perf_counter() - t
            t = time.perf_counter()
            for name, stream in (("input", offer.original), ("output", offer.output)):
                w = payload(f, str(i) + "/" + name + "/", alphabet, stream)
                volume.update({name + "_" + k: v for k, v in w.items()})
            note["transport"] += time.perf_counter() - t
    t = time.perf_counter()
    thresholded = np.concatenate(
        [
            threshold(select_field(x[i : i + BATCH], method["plane"]), method["q"], method["flip"])
            for i in range(0, len(x), BATCH)
        ]
    )
    note["threshold"] = time.perf_counter() - t
    t = time.perf_counter()
    ids = nearest(index, x)
    neighbours = renders[ids] == 0
    note["gallery"] = time.perf_counter() - t
    all_ink = np.concatenate(masks)
    evidence = dict(
        score=np.concatenate(logits),
        brush=all_ink,
        threshold=thresholded,
        nearest=neighbours,
        address=ids,
        donor=exchange(rows),
    )
    with arraysfile.open("xb") as f:
        np.savez(f, **evidence)
    return dict(
        n=len(x),
        sources=stamp(x),
        archive=sha(raw),
        arrays=sha(arraysfile),
        prediction=stamp(all_ink),
        frames=dict(volume),
        seconds=dict(note),
        wall=time.perf_counter() - started,
    )


def run(pin):
    start = time.perf_counter()
    cg = cpu()
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    fixed = paths()
    fit, method = admitted(pin)
    alphabet = banks()
    engine = Tracer.load(pin)
    db = arrays()
    train = panel(fit["source"], "train")
    index = gallery(take(db["rubbing"], train, "rubbing"))
    renders = take(db["facsimile"], train, "facsimile")
    # Locked memory maps. Only training indices are dereferenced for the target image bank.
    del db["facsimile"]
    output = {}
    for split in PANELS:
        rows = panel(fit["source"], split)
        x = take(db["rubbing"], rows, "rubbing")
        output[split] = holdout(x, split, alphabet, engine, method, index, renders, rows)
        print(split, output[split]["seconds"], flush=True)
    assert fixed == paths() and sha(FIT) == pin
    write(
        FREEZE,
        dict(fit=pin, source=fit["source"], code=fixed, panels=output, resources=receipt(cg, start)),
    )
    print(sha(FREEZE), receipt(cg, start))


def sealed(pin):
    report = verify(FREEZE, pin)
    assert report["code"] == paths() and tuple(report["panels"]) == PANELS
    fit, method = admitted(report["fit"])
    assert fit["source"] == report["source"]
    alphabet = banks()
    xdb = arrays(("rubbing",))["rubbing"]
    result = {}
    for k in PANELS:
        meta = report["panels"][k]
        raw = LOCAL / (k + "-image.zip")
        file = LOCAL / (k + "-image.npz")
        assert sha(raw) == meta["archive"] and sha(file) == meta["arrays"]
        rows = panel(fit["source"], k)
        x = take(xdb, rows, "rubbing")
        assert stamp(x) == meta["sources"]
        with np.load(file, allow_pickle=False) as f:
            out = {n: f[n] for n in f.files}
        assert len(rows) == len(out["score"]) == meta["n"] and np.isfinite(out["score"]).all()
        assert np.array_equal(out["donor"], exchange(rows)) and stamp(out["brush"]) == meta["prediction"]
        c = fit["chosen"]["cutoff"]
        assert np.array_equal(out["brush"], out["score"] >= np.log(c / (1 - c)))
        with ZipFile(raw) as z:
            assert len(z.namelist()) == len(set(z.namelist())) == 6 * ((len(x) + BATCH - 1) // BATCH)
            for i in range(0, len(x), BATCH):
                examine(z, str(i) + "/input/", alphabet, read_pixels(x[i : i + BATCH]))
                examine(z, str(i) + "/output/", alphabet, visual(out["brush"][i : i + BATCH]))
        result[k] = (rows, x, out)
    return report, fit, method, result


if __name__ == "__main__":
    run(sys.argv[1])
