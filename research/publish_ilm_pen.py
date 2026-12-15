"""Reconstruct the printer from its original fit, emitting only serving data."""

from hashlib import sha256
from pathlib import Path
import json
import os

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file

from radial.ilm.writing import FIT
from radial.stream_whole_ink_desk import release
from research import pack_stream_draws as packing

PLAN = "8a5a6e82516acfa00f691f3855a91476590aa195d63fe930cea26b5ebcb43588"
BASE = Path("evidence/stream-v1/ilm/distribution/")
PEN = Path("models/glyph-stream/pen")
USE = Path("research/publish_ilm_pen.py")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def publish(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(path)
    else:
        with path.open("xb") as writer:
            writer.write(data)


def main():
    if not __debug__ or digest(BASE / "protocol.md") != PLAN:
        raise ValueError("Check the release plan")
    path, spec = release("whole", FIT)
    classes = packing.open_seal(spec["atlas"])
    freq = packing.count.restore(classes["source"])
    chars, pixels = packing.picture_set(freq)
    with safe_open(str(packing.training.mixed.HERE / "atlas.safetensors"), framework="np") as table:
        aliases = table.get_tensor("aliases")
        assert len(aliases) == 55829 and not len(np.intersect1d(aliases, chars))
    atlas, weights, ids, reverse = packing.quotient(chars, pixels, freq[chars])
    table = load_file(str(packing.TABLE))
    key = np.full(len(freq), -1, dtype=np.int32)
    key[chars] = ids
    assert np.array_equal(key, table["labels"])
    assert np.array_equal(weights, table["counts"])
    assert np.array_equal(reverse, table["unambiguous"])
    assert atlas.tobytes() == packing.ATLAS.read_bytes()
    assert len(chars) == classes["labels"] == 37951
    assert len(atlas) == classes["shapes"] == 37729
    assert np.sum(reverse >= 0) == classes["singletons"] == 37515
    assert np.array_equal(atlas[ids], pixels)
    # Require every projected scalar to point back to precisely one print.
    singleton = np.flatnonzero(reverse >= 0)
    assert np.array_equal(key[reverse[singleton]], singleton)
    PEN.mkdir(exist_ok=True, parents=True)
    for output, src in (("writer.safetensors", path), ("paint.u8", packing.ATLAS)):
        dest = PEN / output
        if not dest.exists():
            os.link(src, dest)
        assert digest(dest) == digest(src)
    publish(PEN / "unambiguous.i32", reverse.astype("<i4").tobytes())
    files = {
        name: dict(bytes=(PEN / name).stat().st_size, sha256=digest(PEN / name))
        for name in ("writer.safetensors", "paint.u8", "unambiguous.i32")
    }
    record = dict(
        protocol=PLAN,
        source=digest(USE),
        fit=FIT,
        atlas=spec["atlas"],
        parameters=spec["parameters"]["total"],
        files=files,
        prints=len(atlas),
        training_codes=len(chars),
        unambiguous=len(singleton),
        unnamed=len(atlas) - len(singleton),
        excluded_drawings=len(aliases),
        assigned_drawings=0,
    )
    publish(BASE / "printer.json", (json.dumps(record, sort_keys=True, indent=2) + "\n").encode())
    print(digest(BASE / "printer.json"), files)


if __name__ == "__main__":
    main()
