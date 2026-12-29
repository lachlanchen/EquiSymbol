"""Freeze visual consensus and compare exact pruning with direct summation."""

from collections import Counter
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys
import numpy as np

from equisymbol.reading_on import agreement as a, routes
from . import study as s, exhaustive
from .study import c, n, r


def ledger(meta, name):
    x = np.load(n.file(meta, name + ".npy"), allow_pickle=False, mmap_mode="r")
    bias = np.load(n.file(meta, name + "-width.npy"), allow_pickle=False)
    assert x.shape == (meta["search"][name]["windows"], 449)
    return x, bias


def law(raw, width, sizes):
    return routes.Scores(
        raw[:, 0], raw[:, 1:225], raw[:, 225:], width, np.asarray(sizes)
    )


def predict(scores, words, pick, primary, timed):
    tic = perf_counter()
    probs = a.joint(scores)
    made = perf_counter()
    take = a.decide(words, probs)
    end = perf_counter()
    assert take["route"] == [pick[k] for k in ("window", "start", "end")]
    assert abs(np.log(take["route_prob"]) - pick["log_joint"]) < 1e-10
    i, j, z = take["route"]
    raw = s.stream(words, take)
    change = raw != words[i][j:z]
    brute = None
    if timed or (primary and change):
        start = perf_counter()
        direct = exhaustive.scan(words, probs)
        brute = perf_counter() - start
        assert direct == {k: take[k] for k in direct}
    return dict(
        take,
        changed=change,
        density_s=made - tic,
        search_s=end - made,
        direct_s=brute,
        intervals=int(sum(min(k, 48) for w in words for k in range(1, len(w) + 1))),
    )


def main(pin):
    start, b = s.begin(
        "seal",
        s.R / "emit.py",
        s.R / "exhaustive.py",
        n.path("seal"),
        n.path("write"),
        n.path("pickup"),
        n.path("reserve"),
    )
    selection, db, picks = s.inputs(pin)
    maps = {key: ledger(selection, key) for key in s.data.CASES}
    replies = []
    shown = {}
    written = set()
    costs = Counter()

    def write(fd):
        offset = 0
        with ZipFile(fd, "w") as z:
            for row, pick in zip(db.rows, picks, strict=True):
                windows = row["windows"]
                lengths = list(map(len, windows))
                arms = {}
                timed = row["i"] < 16
                for key, (matrix, bias) in maps.items():
                    p = law(matrix[offset : offset + len(windows)], bias, lengths)
                    rec = predict(p, windows, pick[key], key == "predict", timed)
                    raw = db.ink(s.stream(windows, rec))
                    sha = c.digest(raw)
                    if sha not in shown:
                        eqg, img, boxes = r.emit(raw)
                        assert r.check_surface(eqg, img, boxes) == raw
                        packet = dict(boxes=boxes)
                        for ext, buf in (("eqg", eqg), ("png", img)):
                            packet[ext] = c.digest(buf)
                            member = packet[ext] + "." + ext
                            if member not in written:
                                z.writestr(ZipInfo(member), buf)
                                written.add(member)
                        shown[sha] = packet
                    arms[key] = dict(rec, display=sha, packet=shown[sha])
                    costs.update(rec["proof"])
                    costs["routes"] += rec["intervals"]
                    costs["trajectory_s"] += rec["density_s"]
                    costs["search_s"] += rec["search_s"]
                    if rec["direct_s"] is not None:
                        costs["verified"] += 1
                    if timed:
                        costs["sample"] += 1
                        costs["sample_search_s"] += rec["search_s"]
                        costs["sample_direct_s"] += rec["direct_s"]
                offset += len(windows)
                replies.append(dict(id=row["id"], arms=arms))
                if len(replies) % 250 == 0:
                    print(len(replies), len(shown), offset, flush=True)
        assert all(len(mat) == offset for mat, _ in maps.values())

    files = {"pixels.zip": c.install(s.W / "pixels.zip", write)}
    files["answers.gz"] = c.rows(s.W / "answers.gz", replies)
    with ZipFile(c.check(s.W / "pixels.zip", files["pixels.zip"])) as z:
        assert len(z.namelist()) == len(written) and set(z.namelist()) == written
        for sig, item in shown.items():
            assert c.digest(r.archive(z, item)) == sig
    assert costs["sample"] == 16 * len(s.data.CASES) * len(n.PANELS)
    # Report work counts separately from the exact per-question inequalities.
    del costs["lower52"], costs["upper52"]
    s.publish(
        "seal",
        start,
        b,
        files=files,
        questions=len(replies),
        outputs=len(replies) * len(maps),
        surfaces=len(shown),
        navigation=pin,
        counts=dict(costs),
        all_physical=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
