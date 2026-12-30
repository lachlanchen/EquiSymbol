"""Encode visual lessons once and prove one owner per requested interval."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import gc
import hashlib
import numpy as np

from research.reading_windows import build
from . import study as s, sources
from .study import c

RULE = "1e1508e86eb50e72ffb3f51ba0116767472772de3c49c6c041890f1cd070c8b0"
LOCK = "ecb19445f6fc695c310af2d2484d7d7d766782da118a36677c557e2c12440692"
BAG = s.W / "course"


def files():
    parents, tiles = build.dependency()
    return [
        c.check(s.A / "learning.md", RULE),
        s.R / "course.py",
        s.R / "sources.py",
        s.old.R / "reserve.py",
        c.check(s.path("roster"), LOCK),
        s.old.R / "build.py",
        "equisymbol/visible_reply.py",
        "radial/stream_attention_transfer.py",
        "radial/stream_pointer_vision.py",
        "radial/ilm/paper.py",
        "equisymbol/phrase_runs.py",
        "equisymbol/phrase_runs.cpp",
        "equisymbol/window_reader.py",
        "equisymbol/phrase_reader.py",
        "research/visual_evidence/project.py",
        "research/visual_support/course.py",
        "research/visual_language/cache.py",
        *parents.values(),
        *tiles,
    ]


def addresses(rows, folder):
    with np.load(folder / "train/index.npz", allow_pickle=False) as ar:
        labels = ar["targets"]
        meta = ar["records"]
        windows = ar["data"]
    pooled = np.full_like(labels, -1)
    first = pooled.copy()
    maximum = 1
    positions = 0
    for i, v in enumerate(rows):
        start, n, _, q, length = map(int, meta[i])
        assert q == len(v["question"]) and length == len(v["passage"])
        keys = {}
        maximum = max(maximum, len(v["groups"]))
        for k, g in enumerate(v["groups"]):
            assert len({v["passage"][a:b] for a, b in g}) == 1
            assert sorted(g) == g and g and all(0 <= a < b <= length for a, b in g)
            for h, addr in enumerate(g):
                key = tuple(addr)
                assert key not in keys
                keys[key] = (k, h == 0)
        positions += len(keys)
        arr = build.net.windows(length, q)
        assert len(arr) == n
        for offset, w in enumerate(arr, start):
            assert windows[offset, 5] == i
            for j, site in enumerate(labels[offset]):
                if site < 0:
                    break
                a, b = divmod(int(site), sources.ITEM)
                a += w.origin - q
                b += a + 1
                assert int(site) == w.address(a, b) + q * sources.ITEM
                k, earliest = keys.pop((a, b))
                pooled[offset, j] = k
                if earliest:
                    first[offset, j] = k
        assert not keys
    assert np.array_equal(labels >= 0, pooled >= 0)
    assert int((pooled >= 0).sum()) == positions
    np.savez(folder / "identities.npz", pooled=pooled, first=first, limit=maximum)
    return dict(
        items=int((first >= 0).sum()),
        addresses=positions,
        max_items=maximum,
        max_marks_per_view=labels.shape[1],
    )


def prior(cfg):
    # Reconstruct the previous training order and check its published digest.
    parent = s.old.read("course", s.COURSE)
    parts, _ = build.filtered()
    rows = parts["train"]
    seed = hashlib.sha256()
    docs = set()
    qs = set()
    for v in rows:
        seed.update(v["id"].encode())
        docs.add(sources.token(v, "passage"))
        qs.add(sources.token(v, "question"))
    assert seed.hexdigest() == parent["source_order"]["train"]
    seen = Counter()
    flags = []
    for row in s.rows(cfg, sources.QUESTIONS):
        prior = bool(row["group"] in docs)
        question = sources.token(row, "question") in qs
        group = row["collection"]
        flags.append([row["id"], prior, question])
        seen[group + "_page"] += prior
        seen[group + "_question"] += question
    assert len(flags) == cfg["questions"]
    return dict(records=len(rows), overlap=dict(seen), order=seed.hexdigest()), flags


def main():
    t, b = s.begin("course", *files(), s.old.path("course"))
    cfg = s.read("roster", LOCK)
    old, flags = prior(cfg)
    print("older", old, flush=True)
    gc.collect()
    rows = list(s.rows(cfg, sources.TRAIN))
    dev = list(s.rows(cfg, sources.QUESTIONS))
    p = {x["group"] for x in dev}
    prompts = {sources.token(x, "question") for x in dev}
    terms = set()
    assert len(rows) == cfg["fit"] == 57998 and not BAG.exists()
    for x in rows:
        assert (
            sources.token(x, "passage") not in p
            and sources.token(x, "question") not in prompts
        )
        terms.update(x["passage"])
        terms.update(x["question"])
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp) / BAG.name
        root.mkdir()
        c.rows(root / "inherited.gz", flags)
        glyph, summary, lex, idx = build.table(terms, root)
        grid = build.geometry()
        np.save(root / "geometry.npy", grid, allow_pickle=False)
        counts = build.encode(rows, root / "train", glyph, lex, idx, grid)
        print("views", counts, flush=True)
        details = addresses(rows, root)
        assert details["items"] == sum(z["items"] for z in cfg["training"].values())
        assert details["addresses"] == sum(z["sites"] for z in cfg["training"].values())
        root.rename(BAG)
    pins = c.pins(sorted(f for f in BAG.rglob("*") if f.is_file()))
    s.finish(
        "course",
        t,
        b,
        files=pins,
        counts=dict(train=counts),
        inventory=summary,
        verified=True,
        roster=LOCK,
        details=details,
        inherited=old,
        bytes=sum(Path(k).stat().st_size for k in pins),
    )


if __name__ == "__main__":
    main()
