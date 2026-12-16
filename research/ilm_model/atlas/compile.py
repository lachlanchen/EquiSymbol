"""Compare the complete two-print relation against the browser's pixel-only handoff.

No question corpus, answer key, learned weights or atlas lookup is used.
"""

from __future__ import annotations

import base64
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from radial.build_web_pen import inventory
from research.stream_legend import sha, write

PUBLIC = Path("evidence/stream-v1/ilm/model/atlas/")
LOCAL = Path(".local/stream-v1/ilm/model/atlas/")
DIR = Path("research/ilm_model/atlas/")
ATLAS = Path("docs/forms.html")
EXPECTED = "cdf871d2012fce349801baa7f14425f08e38c70da01c0ccb8566f30a585da8ed"
REGISTRATION = "6dea05463307b0792ed848807b40e5d5aeea330aafd8c8e3558111ca4d285eee"
RECEIPT = PUBLIC / "map.json"
SCRIPT = DIR / "map.cjs"


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def inputs():
    require(sha(ATLAS) == EXPECTED, "Changed atlas")
    require(sha(PUBLIC / "protocol.md") == REGISTRATION, "Changed protocol")
    with ATLAS.open("rb") as f:
        raw = (
            f.read().split(b'<script type="application/json" id="pack">', 1)[1].split(b"</script>", 1)[0]
        )
    font = json.loads(raw)["font"]
    tg = font["tiles"]
    tiles = gzip.decompress(base64.b64decode(tg["data"], validate=True))
    require(len(tiles) == tg["bytes"] and sha256(tiles).hexdigest() == tg["sha"], "Atlas drawings")
    left = inventory()
    return dict(**left, names=font["chars"].encode("utf-8"), tiles=tiles)


def save(files, base):
    for key, value in files.items():
        (base / key).write_bytes(value)


def files():
    return {
        str(p): sha(p)
        for p in [
            ATLAS,
            PUBLIC / "protocol.md",
            DIR / "compile.py",
            SCRIPT,
            Path("radial/offline/pen_input.js"),
            Path("radial/offline/atlas_bridge.js"),
            Path("radial/offline/chronicle_reader.js"),
            Path("radial/build_web_pen.py"),
            Path("tests/atlas_bridge_check.cjs"),
        ]
    }


def authenticate(expected):
    require(sha(RECEIPT) == expected, "Unsealed relation")
    obj = json.loads(RECEIPT.read_bytes())
    require(obj["bindings"] == files(), "Changed relation sources")
    data = inputs()
    require(obj["images"] == {k: sha256(v).hexdigest() for k, v in data.items()}, "Printing digests")
    return obj, data


def recount(data):
    left = data["alphabet"].decode("utf-8")
    right = data["names"].decode("utf-8")
    require(len(left) == len(set(left)) and len(right) == len(set(right)), "Character inventory")
    # Independently expand the four levels and convert ink to display luminance.
    pixels = np.frombuffer(data["atlas"], dtype="u1").reshape(len(left), 256)
    whole = np.unpackbits(pixels, axis=1).reshape(len(left), 1024, 2) @ np.array([170, 85], dtype="u1")
    actual = 255 - np.frombuffer(data["tiles"], dtype="u1").reshape(len(right), 1024)
    target = {}
    names = {}
    for i, c in enumerate(right):
        names[c] = target.setdefault(bytes(actual[i]), i)
    keys = list(map(bytes, whole))
    counts = Counter(keys)
    labels = defaultdict(Counter)
    for k, c in zip(keys, left, strict=True):
        if c in names:
            labels[k][names[c]] += 1
    matches = {k: (next(iter(z)) if len(z) == 1 else -2) for k, z in labels.items()}
    table = np.array([matches.get(k, -1) for k in keys], dtype="<i4")
    resolved = table >= 0
    visible = whole.copy()
    visible[resolved] = actual[table[resolved]]
    conversion = resolved & (visible != whole).any(axis=1)
    routes = Counter(
        {
            "converted": int(conversion.sum()),
            "identical": int((resolved & ~conversion).sum()),
            "unlisted": int((table == -1).sum()),
            "ambiguous": int((table == -2).sum()),
        }
    )
    stats = dict(
        left=len(left),
        right=len(right),
        leftKeys=len(counts),
        rightKeys=len(target),
        common=len(set(left) & set(right)),
        commonKeys=len(labels),
        unlisted=len(counts) - len(labels),
        ambiguous=sum(1 for z in labels.values() if len(z) > 1),
        aliased=sum(n > 1 for n in counts.values()),
        conflictingCodes=sum(z.total() for z in labels.values() if len(z) > 1),
        resolved=sum(z.total() for z in labels.values() if len(z) == 1),
        ceiling=sum(max(z.values()) for z in labels.values()),
        unpairedAliases=sum(counts[k] - v.total() for k, v in labels.items()),
    )

    def grade(img):
        return sum(
            1 for i, c in enumerate(left) if c in names and np.array_equal(img[i], actual[names[c]])
        )

    raw = grade(whole)
    after = grade(visible)
    require(stats["resolved"] <= after <= stats["ceiling"] <= stats["common"], "Deterministic ceiling")

    def pages(images):
        state = sha256()
        for j in range(0, len(images), 256):
            rgb = np.repeat(images[j : j + 256, :, None], 4, axis=-1)
            rgb[:, :, 3] = 255
            state.update(rgb)
        return state.hexdigest()

    return dict(
        stats=stats,
        routes={k: v for k, v in routes.items() if v},
        before=pages(whole),
        after=pages(visible),
        table=sha256(table.tobytes()).hexdigest(),
    ), dict(
        raw_matches=raw,
        final_matches=after,
        conflict_matches=after - stats["resolved"],
        resolved_with_extra_names=int(resolved.sum()) - stats["resolved"],
    )


def main():
    require(not RECEIPT.exists(), "Existing receipt")
    t = perf_counter()
    data = inputs()
    bind = files()
    ref, counts = recount(data)
    with tempfile.TemporaryDirectory() as dst:
        save(data, Path(dst))
        run = subprocess.run(["node", SCRIPT, dst], check=True, capture_output=True)
        reply = json.loads(run.stdout)
    profile = reply.pop("timing_ms")
    require(reply == ref, ("Mismatch", reply, ref))
    require(bind == files(), "Sources changed during enumeration")
    elapsed = perf_counter() - t
    write(
        RECEIPT,
        dict(
            schema="atlas.relation.v1",
            bindings=bind,
            images={k: sha256(v).hexdigest() for k, v in data.items()},
            enumeration=ref,
            common=counts,
            wall_seconds=elapsed,
            browser_ms=profile,
        ),
    )
    print("terminal", sha(RECEIPT), ref["stats"], counts)


if __name__ == "__main__":
    main()
