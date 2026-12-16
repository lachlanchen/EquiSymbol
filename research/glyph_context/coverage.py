"""Reconstruct the fitted reader's page order and what the library contributed.

Run with the local fit material. Prints hashes, counts and aggregate training
statistics. Never opens any held split, private reference wording or image.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("evidence/stream-v1")
STUDY = ROOT / "glyph-context"
TRAIN = Path(".local/stream-v1")
PINS = {
    "trial": "72652e6d8de5b8fbd67ed0a5b79ef12aa9a4bf16424b876f181ecc4d67945cf5",
    "pretrain": "fc02972288c7ee77983c893c56577fa00903c213f0dadaf433b9e1a2926aa565",
}


def check(path, expected):
    with path.open("rb") as f:
        h = hashlib.sha256()
        while block := f.read(1 << 20):
            h.update(block)
        if h.hexdigest() != expected:
            raise ValueError("Source changed " + str(path))
    return h.hexdigest()


def read(path, expected):
    check(path, expected)
    return json.loads(path.read_bytes())


def recount():
    if not __debug__:
        raise RuntimeError("Enable checks")
    job = read(STUDY / "pretrain.json", PINS["pretrain"])
    trial = read(STUDY / "trial.json", PINS["trial"])
    planned = job["job"]
    assert planned["trial"] == PINS["trial"] and planned["arm"] == "pretrain"
    assert not planned["parent"]
    page = read(ROOT / "page-encoder/source.json", trial["bindings"]["corpus"])
    bound = page["bindings"]
    mix_path = ROOT / "pretrain/mixture.json"
    mix = read(mix_path, bound[str(mix_path)])
    libpath = ROOT / "documents/library.json"
    old = read(libpath, bound[str(libpath)])
    auditpath = ROOT / "documents/library-check.json"
    audit = read(auditpath, mix["bindings"][str(auditpath)])
    assert audit["source"] == mix["bindings"][str(libpath)] == bound[str(libpath)]
    catalog = audit["reproduced_counts_by_source"]["fit"]
    summary = audit["cases"]["fit"]
    assert sum(catalog.values()) == old["documents"]["fit"] == summary["ok"]
    assert not audit["crossed_groups"] and not audit["duplicates"] and not audit["full_reading_failures"]
    ledger = {}
    for ext in ("fit.u16", "fit.idx"):
        path = TRAIN / "documents/library" / ext
        assert bound[str(path)] == old["files"][ext]
        ledger[ext] = check(path, bound[str(path)])
    for name in ("library", "early-books"):
        path = TRAIN / "page-encoder/source" / f"fit-{name}.idx"
        ledger[path.name] = check(path, page["files"][path.name])
    file = Path(job["file"])
    check(file, job["weights"])
    blocks = read(file.parent / "history.json", job["history"])
    assert len(blocks) == 256 and blocks[-1] == job["last"]
    for i, b in enumerate(blocks):
        assert b["first"] == i * 128 + 1 and b["last"] == (i + 1) * 128
        s = b["restoration"]
        assert s["steps"] == 128 and s["probes"] == s["hidden"]["n"] + s["visible"]["n"]
    draw = planned["windows"]
    assert draw["steps"] == trial["pretrain"] == planned["total"] == job["step"] == 32768
    assert draw["slots"] == job["visual_positions"] == draw["steps"] * 128 * page["window"]
    assert draw["seed"] == 8122701 and page["window"] == 768
    assert list(draw["groups"]) == mix["sources"]
    g = np.random.Generator(np.random.PCG64(draw["seed"]))
    parts = []
    detail = {}
    for key, name in enumerate(mix["sources"]):
        source = page["fit"]["groups"][name]
        spec = draw["groups"][name]
        n, k = source["pages"], spec["windows"]
        assert (
            n == spec["available"]
            and 0 < k <= n <= 2**26
            and k == spec["unique"]
            and not spec["repeated"]
        )
        assert source["positions"] + source["padding"] == 768 * n
        assert source["records"] == mix["statistics"][name]["records"]
        ids = np.arange(n) if n == k else g.choice(n, size=k, replace=False)
        assert len(np.unique(ids)) == k and ids.min() >= 0 and ids.max() < n
        parts.append((ids + key * (2**26)).astype("<u4"))
        record = dict(available=n, scheduled=k, positions=768 * k)
        if name in ("library", "early-books"):
            assert k == n and not source["excluded"]
            assert 2 * source["records"] + source["glyphs"] == source["positions"]
            record.update(
                records=source["records"],
                characters=source["glyphs"],
                boundaries=source["records"] * 2,
                padding=source["padding"],
            )
        detail[name] = record
    assert detail["library"]["records"] == summary["ok"]
    assert detail["library"]["characters"] == summary["characters"]
    flat = np.concatenate(parts)
    g.shuffle(flat)
    assert len(flat) == 128 * 32768
    digest = hashlib.sha256(flat.tobytes()).hexdigest()
    assert digest == draw["bytes_sha256"]
    lanes = (flat >> 26).reshape(256, -1)
    for i, d in enumerate(detail.values()):
        chunks = np.count_nonzero(lanes == i, axis=1)
        assert chunks.sum() == d["scheduled"]
        d.update(
            chunks_present=int((chunks > 0).sum()),
            per_128_updates=[int(chunks.min()), int(chunks.max())],
        )

    def hidden(items):
        probes = [x["restoration"]["hidden"] for x in items]
        return dict(queried=sum(x["n"] for x in probes), correct=sum(x["exact"] for x in probes))

    return dict(
        bindings={
            **PINS,
            "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "input": trial["bindings"]["corpus"],
            "library": audit["source"],
            "source_check": mix["bindings"][str(auditpath)],
            "files": ledger,
            "history": job["history"],
            "trained": job["weights"],
        },
        windows=len(flat),
        positions=draw["slots"],
        order=digest,
        updates=job["step"],
        chunks=len(blocks),
        sources=detail,
        library_by_collection=catalog,
        book_records=summary["books"],
        book_labels=audit["books"],
        hidden_probes={
            "first_1024": hidden(blocks[:8]),
            "last_1024": hidden(blocks[-8:]),
            "total": hidden(blocks),
        },
        scope="Reconstruction from signed fit inputs, order and completed updates. No per-sample hardware trace or claim of knowledge retention.",
    )


if __name__ == "__main__":
    print(json.dumps(recount(), indent=2, ensure_ascii=False))
