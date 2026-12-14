"""A drawing enters by image. Its proposed exemplar leaves by immutable image address."""

from __future__ import annotations
import numpy as np
from research import stream_oracle_data as data, compile_stream_oracle as compiler
from research.stream_legend import sha, read
from research.stream_oracle_fit import TAGS, PUBLIC, LOCAL

SOURCE = "affed90cc91fd6e28abc0a828eab8b94bb53123888383e5ef8eea7ae9ebf6bb3"
SOURCE_AUDIT = "8b985f1ff641c07b22b9db3b4ddbbd2f235118ebd5f27d1f8322d08755dcbb3e"
FREEZE = PUBLIC / "answers.json"
KEYS = ("first", "five", "literal", "short")
SPLITS = data.NAMES[1:]
IMPLEMENTATION = [
    "research/stream_oracle_release.py",
    "research/emit_stream_oracle.py",
    "research/stream_oracle_data.py",
    "radial/stream_sign_index.py",
    "radial/stream_example_bank.py",
    "radial/stream_folio.py",
    "radial/glyph_sign.py",
    "radial/stream_open_sign.py",
]


def authenticate():
    root = data.authorize(SOURCE)
    check = data.PUBLIC / "source-check.json"
    if sha(check) != SOURCE_AUDIT or read(check)["sources"] != SOURCE:
        raise ValueError("different physical panel")
    return root


def assets(meta, part):
    if part not in data.NAMES:
        raise ValueError(part)
    filename = part + ".u8"
    p = data.LOCAL / filename
    n = meta["counts"][part]["total"]
    if (sha(p), p.stat().st_size) != (meta["files"][filename], n * 48 * 48):
        raise ValueError("damaged raster inputs")
    return np.memmap(p, mode="r", dtype=np.uint8, shape=(n, 48, 48))


def anchors():
    # Only training categories can define slots. Names play no role in their order.
    groups = {}
    for r in data.records("train", SOURCE):
        if not r["eligible"]:
            continue
        w = groups.setdefault(r["category"], [])
        if len(w) < 5:
            w.append((r["index"], r["sha256"]))
    sizes = np.array([len(w) for w in groups.values()], np.int32)
    support = [v for w in groups.values() for v in w]
    category = np.array(list(groups), np.int32)
    return dict(
        sizes=sizes,
        train=np.array([i for i, _ in support], np.int32),
        classes=category,
        source=np.array([bytes.fromhex(h) for _, h in support], dtype="V32"),
    )


def reserve(arrays):
    a = arrays["sizes"]
    early = np.cumsum(np.r_[0, a[:-1]]).astype(np.int32)
    return {"first": (early, np.ones_like(a)), "five": (np.arange(int(a.sum()), dtype=np.int32), a)}


def chunks(n, amount):
    for j in range(0, n, amount):
        yield slice(j, min(j + amount, n))


def bookname(split, tag):
    if tag not in (*TAGS, "dice") or split not in SPLITS:
        raise ValueError((split, tag))
    return f"{split}-{tag}.npz"


def checked(pin):
    if not pin or sha(FREEZE) != pin:
        raise ValueError("missing external answer digest")
    r = read(FREEZE)
    if r["source"] != SOURCE or r["review"] != SOURCE_AUDIT:
        raise ValueError("wrong population")
    coded = compiler.verify(r["codes"])
    if r["arms"] != coded["inputs"] or set(r["bindings"]) != set(IMPLEMENTATION):
        raise ValueError("mismatched eyes")
    data.check(r["bindings"])
    manifest = authenticate()
    expected = {bookname(part, t) for part in SPLITS for t in (*TAGS, "dice")} | {"anchors.npz"}
    if set(r["files"]) != expected:
        raise ValueError("incomplete conditions")
    data.check({LOCAL / name: v for name, v in r["files"].items()})
    a = anchors()
    with np.load(LOCAL / "anchors.npz") as g:
        if set(g.files) != set(a) or any(not np.array_equal(g[k], v) for k, v in a.items()):
            raise ValueError("support order changed")
    for part in SPLITS:
        count = manifest["counts"][part]["total"]
        if r["population"][part] != count:
            raise ValueError(part)
        for t in (*TAGS, "dice"):
            with np.load(LOCAL / bookname(part, t), allow_pickle=False) as x:
                for key, (ix, sizes) in reserve(a).items():
                    slot = x[key + "_rank"]
                    selected = x[key + "_support"]
                    start = np.cumsum(np.r_[0, sizes[:-1]])[slot[:, 0]]
                    if (
                        slot.shape != (count, 5)
                        or selected.shape != (count,)
                        or slot.min() < 0
                        or slot.max() >= len(sizes)
                    ):
                        raise ValueError("address space")
                    if np.any((selected < start) | (selected >= start + sizes[slot[:, 0]])):
                        raise ValueError("foreign address")
                    if not np.array_equal(x[key + "_sha256"], a["source"][ix[selected]]):
                        raise ValueError("wrong picture")
                for k in ("first", "five") if t == "dice" else KEYS:
                    ids = x[k + "_rank"]
                    if ids.shape != (count, 5) or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any():
                        raise ValueError("ranking shape")
                    if ids.min() < 0 or ids.max() >= (12480 if k in KEYS[2:] else len(a["sizes"])):
                        raise ValueError("rank outside catalogue")
                    if t != "dice":
                        p = x[k + "_confidence"]
                        if p.shape != (count,) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
                            raise ValueError("confidence")
    return r, a, manifest
