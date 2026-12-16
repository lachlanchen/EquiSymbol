"""Recover only the missing input-side spelling aliases from the original ink table."""

import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def derive():
    path = Path("evidence/stream-v1/page-encoder/writing/whole-ink/atlas.json")
    assert sha(path) == "29dd4569ff5dbb6265fdc206dd9bb170924fe25b15a2deb03ed3359dc45e5791"
    doc = json.loads(path.read_bytes())
    old = Path(".local/stream-v1/page-encoder/writing/whole-ink/teacher.safetensors")
    assert sha(old) == doc["teacher"]
    tables = load_file(str(old))
    letters = tables["labels"]
    root = Path("models/glyph-stream/pen")
    assert (
        sha(root / "unambiguous.i32")
        == "54dda71bb430e8b860558e00f0adf7ab6f62d3b97ba5d76f03668acf5a502979"
    )
    names = np.fromfile(root / "unambiguous.i32", "<i4")
    assert np.array_equal(tables["unambiguous"], names)
    bank = np.fromfile(root / "paint.u8", "u1").reshape(-1, 256)
    assert len(bank) == len(names) == 37729
    values = np.flatnonzero(letters >= 0)
    assert len(values) == 37951 and len(set(letters[values].tolist())) == 37729
    parts = {}
    for c in values:
        i = int(letters[c])
        if names[i] < 0:
            parts.setdefault(i, []).append(int(c))
        else:
            assert names[i] == c
    assert len(parts) == 214 and all(len(k) > 1 for k in parts.values())
    assert sum(map(len, parts.values())) == 436
    # Check every spelling present in the earlier, smaller printer too.
    raw = Path(".local/stream-v1/ilm/redraw/projection.safetensors")
    assert sha(raw) == "79e1ebe736ddb9dcfe518e9d672325ee0148586adac403cb6fea8e2d66fe153c"
    prior = load_file(str(raw))
    assert np.array_equal(bank[letters[prior["codepoints"]]], prior["palette"])
    return (json.dumps(sorted([k, v] for k, v in parts.items()), separators=(",", ":")) + "\n").encode()


def main():
    out = Path("models/glyph-stream/lessons/aliases.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = derive()
    if not out.exists():
        with out.open("xb") as f:
            f.write(raw)
    assert out.read_bytes() == raw
    print(sha(out), len(raw))


if __name__ == "__main__":
    main()
