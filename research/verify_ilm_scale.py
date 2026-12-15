"""Rebuild scores with a signed integer contraction, including every losing key."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from research import scale_ilm_alphabet as experiment
from research.stream_legend import read, sha, write

OUT = experiment.PUBLIC / "verification.json"
data = experiment.old.data


def independent(x, y):
    # Use an explicit int32 reduction. No float matrix products on this path.
    def quant(a):
        factor = np.max(np.abs(a), axis=1).astype("f4")
        factor[factor == 0] = np.float32(1)
        narrow = np.rint((a / factor[:, None]) * np.float32(127))
        assert np.max(abs(narrow)) <= 127
        return narrow.astype(np.int32), factor.astype("d")

    q, s = quant(x)
    k, t = quant(y)
    dots = np.einsum("id,jd->ij", q, k, dtype=np.int32, optimize=False)
    return dots.astype("d") * t[None, :], s


def full_check(q, k, sets):
    digest = sha256()
    n = len(q)
    check = experiment.original.check(q, k, [dict(full=r) for r in sets["full"]], "full")
    assert check["comparisons"] == len(q) * len(k)
    for m in ("scaled", "float16"):
        rows = sets[m]
        assert len(rows) == n
        for i in range(0, n, 64):
            panel = rows[i : i + 64]
            x = q[i : i + 64]
            if m == "scaled":
                z, s = independent(x, k)
                digest.update(z.astype("<f8", copy=False).tobytes())
            else:
                z = (x.astype("e").astype("d") @ k.astype("e").astype("d").T).astype("f4")
            chosen = []
            for j in ("position", "other"):
                idx = z.argmax(1)
                assert idx.tolist() == [r[j] for r in panel]
                a = np.arange(len(idx))
                selected = z[a, idx].astype("d")
                if m == "scaled":
                    selected = selected * s / 16129
                chosen.append(selected)
                z[a, idx] = -np.inf
            for name, score in zip(
                ("score", "runner_up", "gap"), (*chosen, chosen[0] - chosen[1]), strict=True
            ):
                assert score.tolist() == [r[name] for r in panel]
    return digest.hexdigest()


def recount(queries, labels, truth, observed, record):
    previous = observed["full"]
    for name, rows in observed.items():
        assert len(rows) == len(previous) == len(truth)
        ok = baseline = up = down = different = runners = same = 0
        for h, b, t in zip(rows, previous, truth, strict=True):
            assert h["view"] == 0 and h["position"] != h["other"]
            also = b["position"] == h["position"]
            next_one = b["other"] != h["other"]
            different += int(not also)
            runners += int(next_one)
            same += int(also and next_one)
            left = labels[h["position"]] == t
            right = labels[b["position"]] == t
            ok += int(left)
            baseline += int(right)
            up += int(left and not right)
            down += int(right and not left)
        outcome = record["methods"][name]["outcomes"]
        n = len(queries)
        inferred = dict(
            n=n,
            correct=ok,
            previous=baseline,
            gains=up,
            losses=down,
            changed=different,
            next_changed=runners,
            winner_kept_next_changed=same,
            qualified=(different * 100 <= n and (down - up) * 100 <= n),
        )
        assert all(outcome[j] == z for j, z in inferred.items()) and ok - baseline == up - down
        physical = record["methods"][name]["delivery"]
        assert physical["positions"] == n and physical["source"] == queries.fingerprint


def main(pin):
    t = perf_counter()
    root = data.cpu()
    if OUT.exists() or not __debug__ or sha(experiment.RESULT) != pin:
        raise ValueError("need original precision result")
    f = read(experiment.RESULT)
    assert (
        sha(experiment.ROWS) == f["rows"]
        and f["program"] == sha(experiment.__file__)
        and f["core"] == sha(experiment.compact.__file__)
    )
    net, ids, mapping, former, old = experiment.restore(f["previous"], f["audit"])
    saved = read(experiment.ROWS)
    book, _, _ = data.alphabet()
    labels = sorted(book, key=lambda c: sha256(f"hand-gallery/{c}".encode("ascii")).digest())
    assert len(labels) == 20975 and f["reference"] == former["indexes"]["full"]["reference"]
    for m, bytes_per in (("full", 513), ("scaled", 133), ("float16", 257)):
        assert f["books"][m]["index_bytes"] == bytes_per * len(labels)
    matrix = experiment.original.embed(net, [book[c] for c in labels])
    panels = {}
    for face in data.PANELS:
        keys = ids["calibration" if face == "long" else "transfer"]
        truth = [keys[i] for i in mapping[face]]
        raster = (data.BANK / (face + ".u8")).read_bytes()
        assert len(raster) == len(truth) * 1024
        query = experiment.original.embed(
            net, [raster[i : i + 1024] for i in range(0, len(raster), 1024)]
        )
        values = saved[face]
        assert values["full"] == [row["full"] for row in old[face]]
        expected = f["panels"][face]
        digest = full_check(query, matrix, values)
        assert digest == expected["scaled_products"]
        inputs = experiment.old.replay.original(face, truth)
        recount(inputs, labels, truth, values, expected)
        panels[face] = dict(
            cells=len(truth),
            positions=len(labels),
            checked_products=len(truth) * len(labels),
            digest=digest,
        )
        print(face, digest, flush=True)
    for name in ("scaled", "float16"):
        assert f["decision"][name] == all(
            f["panels"][k]["methods"][name]["outcomes"]["qualified"] for k in data.TEST
        )
    cost = data.receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 2700
    write(OUT, dict(result=pin, program=sha(Path(__file__)), panels=panels, cost=cost))
    print(sha(OUT), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
