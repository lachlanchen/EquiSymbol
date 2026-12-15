"""Check changed latent planes, run features and untouched answers without reading a gold key."""

from base64 import b64decode
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from radial.stream_edges import Edges
from research import paired_ink_collect as collection
from research.grade_stream_glance import picture
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import write, sha

CHECK = collection.PUBLIC / "audit.json"
source = collection.source
MODELS = collection.optical.METHODS


def geometry(obs, links):
    # Exact contiguous subsequence intersection, independently of the production doubling recurrence.
    values = obs.index.tolist()
    q = obs.query
    values[:q] = [links.get(v, v) for v in values[:q]]
    side = obs.margins.copy()
    side[:, 8:] = 0
    for level, width in enumerate([1, 2, 4, 8, 16]):
        if min(q, len(values) - q) < width:
            break
        left = {}
        for i in range(q - width + 1):
            left.setdefault(tuple(values[i : i + width]), []).append(i)
        shared = set()
        low = 8 + 2 * level
        for i in range(q, len(values) - width + 1):
            key = tuple(values[i : i + width])
            if key in left:
                shared.add(key)
                side[i, low] = 1
                side[i + width - 1, low + 1] = 1
        for key in shared:
            for i in left[key]:
                side[i, low] = 1
                side[i + width - 1, low + 1] = 1
    return sha256(side.tobytes()).hexdigest()


def check(meta, obs, links):
    n = len(links)
    left = obs.index[: obs.query]
    right = obs.index[obs.query :]
    assert len({k for k, _ in links}) == len({v for _, v in links}) == n
    assert {k for k, _ in links} <= set(left) - set(right)
    assert {v for _, v in links} <= set(right) - set(left)
    fake = [(k, links[(i + 1) % n][1]) for i, (k, _) in enumerate(links)]
    flags = {tuple(map(tuple, pairs)): geometry(obs, dict(pairs)) for pairs in ([], links, fake)}
    assert tuple(meta) == MODELS
    for method, res in meta.items():
        test = obs.pictures.copy()
        use = fake if method == "rotated" else [] if method == "raw" else links
        for a, b in use:
            if method == "question":
                test[b] = test[a]
            elif method == "passage":
                test[a] = test[b]
            elif method in ("centre", "rotated"):
                test[a] = test[b] = np.mean(test[[a, b]], axis=0, dtype=np.float64)
        assert sha256(test.tobytes()).hexdigest() == res["first"]
        assert flags[tuple(map(tuple, use))] == res["geometry"]
        assert np.isfinite(res["confidence"]) and 0 < res["confidence"] <= 1


def original():
    _, records = source.old.recorded(source.PRIOR)
    lookup = {}
    for r in records:
        if r["section"] == "mixed" or r["view"] == "erased":
            continue
        key = r["uid"], r["view"]
        assert key not in lookup
        lookup[key] = r
    assert len(lookup) == 1203 + 476 + 606 * 2
    return lookup


def main(pin):
    t = perf_counter()
    cg = cpu()
    if CHECK.exists():
        raise FileExistsError("Keep original audit")
    doc, results = collection.restore(pin)
    eye = collection.optical.Paper(path=collection.SHELL)
    anchors = original()
    count = Counter()
    with ZipFile(collection.OUTPUTS) as files:
        seen = set()
        for row, (meta, q, p) in zip(results, source.reopen(doc["inputs"]["sources"]), strict=True):
            assert all(row[k] == v for k, v in meta.items())
            assert q.fingerprint == row["q"] and p.fingerprint == row["p"]
            obs = eye.observe(q, p)
            check(row["returns"], obs, row["links"])
            before = anchors.pop((row["uid"], row["view"]), None)
            if before is not None:
                assert before["q_pixels"] == row["q"] and before["p_pixels"] == row["p"]
                count["anchors"] += 1
                last = before["arms"]["more"]
                new = row["returns"]["raw"]
                count["same_address"] += (last["left"], last["right"]) == (new["left"], new["right"])
                count["same_pixels"] += last["sha256"] == new["ink"]
            for record in row["returns"].values():
                edge, errors = Edges.receive(b64decode(record["factors"], validate=True))
                assert (
                    not any(errors)
                    and edge.left == record["left"]
                    and edge.left + edge.length == record["right"]
                )
                assert edge.length <= 96 and record["right"] <= len(p)
                data = files.read(record["image"])
                assert sha256(data).hexdigest() == record["image"]
                actual = picture(data)
                assert actual == p.take(range(record["left"], record["right"])).strip_labels()
                assert actual.fingerprint == record["ink"]
                seen.add(record["image"])
                count["verified"] += 1
            if (row["ordinal"] + 1) % 512 == 0:
                print("replayed", row["ordinal"] + 1)
        assert not anchors and seen == set(files.namelist()) and len(seen) == doc["counts"]["distinct"]
    assert count["verified"] == doc["counts"]["answers"] == 25938
    write(
        CHECK,
        dict(
            freeze=pin,
            program=sha(Path(__file__)),
            source=source.PRIOR,
            results=count,
            cost=receipt(cg, t),
        ),
    )
    print(sha(CHECK), count)


if __name__ == "__main__":
    main(*sys.argv[1:])
