"""A content-addressed model, usable in a browser and by the offline scorer."""

import gzip
from hashlib import sha256
from io import BytesIO
import json
from struct import pack as sized

from . import build, pack

BASE = build.HERE
SHARED = build.COMMON
SCRIPT = [
    SHARED / "page.js",
    *[
        BASE / (key + ".js")
        for key in ("join", "packets", "kernels", "session", "open")
    ],
]
SOURCES = [
    *SCRIPT,
    *build.SOURCES,
    SHARED / "pack.py",
    BASE / "pack.py",
    BASE / "observations.py",
    BASE / "bundle.py",
]
MODEL = "open-reader.eqm"
WORKER = "read-engine.js"


def js():
    return "\n".join(p.read_text() for p in SCRIPT).encode()


def encode(eye, reader, grid, trie, notice):
    spec, weights = pack.encode(eye, reader, grid, trie)
    vocabulary, atlas = pack.alphabet()
    wasm = build.compile_wasm()
    body = {**spec, **vocabulary, "credit": notice}
    cfg = json.dumps(
        body, separators=(",", ":"), sort_keys=True, ensure_ascii=False, allow_nan=False
    ).encode()
    cfg += b" " * (-(len(cfg) + len(wasm) + len(atlas)) % 4)
    parts = (cfg, wasm, atlas, weights)
    header = sized("<8sIIII", b"EQBOOK01", *map(len, parts))
    dest = BytesIO()
    with gzip.GzipFile(
        filename="", fileobj=dest, mode="wb", mtime=0, compresslevel=6
    ) as stream:
        for item in [header, *parts]:
            stream.write(item)
    data = dest.getvalue()
    assert len(data) < 80 << 20
    return (
        data,
        dict(
            size=len(data),
            sha=sha256(data).hexdigest(),
            raw=len(header) + sum(map(len, parts)),
        ),
        dict(
            coefficients=len(weights),
            weights=spec["weightSha"],
            wasm=sha256(wasm).hexdigest(),
            program=len(wasm),
            atlas=len(atlas),
            tiles=len(vocabulary["tiles"]),
            camera_alphabet=len(spec["alphabet"]) - 1,
            arena=spec["arena"],
            tensor_count=len(spec["tensors"]),
            engine=sha256(js()).hexdigest(),
        ),
    )
