"""Close physical replies. Recompute the strongest route without the live selector."""

from collections import Counter
import math
import sys
from zipfile import ZipFile, ZipInfo
import numpy as np

from . import study as s, collection as d, release as a
from .study import c
from .release import r


def recompute(raw, length, columns, chosen):
    """Enumerate lengths first, adding unnormalized pair masses within each page."""
    v = raw[:, 0].astype(np.float64)
    left = raw[:, 1:225].astype(np.float64)
    right = raw[:, 225:].astype(np.float64)
    length = length.astype(np.float64)
    winner = int(np.argmax(v))
    assert chosen["evidence"] == winner
    n = int(max(columns))
    assert raw.shape == (len(columns), 449) and len(length) == 48
    # Subtract an upper bound to keep the exponentials in range.
    invalid = np.arange(224) >= columns[:, None]
    left[invalid] = -np.inf
    right[invalid] = -np.inf
    shift = left.max(1) + right.max(1) + length.max()
    best = np.full(len(v), -np.inf)
    begin = np.zeros(len(v), np.int32)
    end = np.zeros(len(v), np.int32)
    total = np.zeros(len(v), np.float64)
    rows = np.arange(len(v))
    for delta in range(min(n, len(length))):
        scores = left[:, : n - delta] + right[:, delta:n] + length[delta]
        score = scores - shift[:, None]
        pos = score.argmax(1)
        total += np.exp(score).sum(1)
        candidate = score[rows, pos]
        keep = (candidate > best) | ((candidate == best) & (pos < begin))
        begin[keep] = pos[keep]
        end[keep] = pos[keep] + delta + 1
        best[keep] = candidate[keep]
    assert np.all(total > 0) and np.all(end <= columns)
    parent = v - np.logaddexp.reduce(v)
    mass = parent + best - np.log(total)
    final = mass.argmax()
    assert [final, begin[final], end[final]] == [
        chosen[k] for k in ("window", "start", "end")
    ]
    checks = {
        "log_joint": mass[final],
        "log_window": parent[winner],
        "log_selected": parent[final],
    }
    if len(mass) > 1:
        checks["log_other"] = np.partition(mass, -2)[-2]
    else:
        assert chosen["log_other"] is None
    diff = max(abs(z - chosen[k]) for k, z in checks.items())
    assert diff < 2e-9 and all(math.isfinite(q) for q in checks.values())
    return float(diff)


def check_selection(data, selection, picks):
    costs = {}
    for key in d.CASES:
        matrix = np.load(
            s.file(selection, key + ".npy"), allow_pickle=False, mmap_mode="r"
        )
        weight = np.load(s.file(selection, key + "-width.npy"), allow_pickle=False)
        pos, err = 0, 0
        for row, item in zip(data.rows, picks, strict=True):
            ns = np.asarray(list(map(len, row["windows"])))
            here = recompute(matrix[pos : pos + len(ns)], weight, ns, item[key])
            pos += len(ns)
            err = max(err, here)
        assert pos == len(matrix) == selection["search"][key]["windows"]
        costs[key] = dict(count=pos, error=err)
        print(key, costs[key], flush=True)
    return costs


def main(pin):
    t, b = s.begin(
        "seal",
        s.R / "seal.py",
        s.path("write"),
        s.path("pickup"),
        s.path("reserve"),
        *a.SOURCES,
    )
    measured, selection, data, picks, assigned, table, known = a.dataflow(pin)
    verified = check_selection(data, selection, picks)
    surfaces = {}
    sent = set()
    tally = Counter()
    lengths = Counter()

    def publish(f):
        with ZipFile(f, "w") as archive:
            for i, (row, item, output) in enumerate(
                zip(data.rows, picks, assigned, strict=True)
            ):
                for arm, record, raw in a.reconstruct(
                    data, row, item, output, table, known
                ):
                    digest = record["display"]
                    tally[arm] += 1
                    lengths[arm] += record["length"]
                    if digest in surfaces:
                        continue
                    packet, image, boxes = r.emit(raw)
                    assert c.digest(raw) == digest
                    surfaces[digest] = dict(
                        eqg=c.digest(packet), png=c.digest(image), boxes=boxes
                    )
                    for part, blob in (("png", image), ("eqg", packet)):
                        key = surfaces[digest][part] + "." + part
                        if key not in sent:
                            archive.writestr(ZipInfo(key), blob)
                            sent.add(key)
                if i % 250 == 249:
                    print(
                        i + 1,
                        sum(tally.values()),
                        len(surfaces),
                        "displayed",
                        flush=True,
                    )

    files = {"ink.zip": c.install(s.W / "ink.zip", publish)}
    files["packets.gz"] = c.rows(
        s.W / "packets.gz", (dict(display=h, **v) for h, v in surfaces.items())
    )
    assert sum(tally.values()) == measured["outputs"] and all(
        tally[k] == len(data.rows) for k in a.METHODS
    )
    temp = dict(files=files)
    with ZipFile(s.file(temp, "ink.zip")) as z:
        assert set(z.namelist()) == sent and len(z.namelist()) == len(sent)
        for i, stored in enumerate(s.records(temp, "packets.gz"), 1):
            assert c.digest(r.archive(z, stored)) == stored["display"]
            if i % 1000 == 0:
                print(i, "checked", flush=True)
        assert i == len(surfaces)
    s.publish(
        "seal",
        t,
        b,
        files=files,
        write=pin,
        counts=tally,
        marks=lengths,
        distinct=len(surfaces),
        members=len(sent),
        verified=verified,
        outputs=sum(tally.values()),
        source=selection["reserve"],
        archive_bytes=(s.W / "ink.zip").stat().st_size,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
