"""Reconstruct both endpoint probabilities and all returned glyphs before label access."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import sys
import struct
import math
import numpy as np
from safetensors import safe_open
from research import emit_ilm_evidence as run, check_stream_horizon as check
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt
from radial.stream_folio import Folio

OUT = run.data.HOME / "audit.json"


def reduce_regions(source, length, bounds):
    # Each row is normalized before it is clipped to its owner's right edge.
    # Sum across starts only after reducing each row's valid ends.
    f = np.asarray(source, dtype=np.float64)
    n = len(f)
    a = f[:, 0]
    a = a - np.logaddexp.reduce(a)
    prior = np.asarray(length, dtype=np.float64)
    if n > 96:
        prior = np.r_[prior, prior[-1] + math.log(96) - np.log(np.arange(97, n + 1))]
    totals = np.full(n, -np.inf)
    peaks = np.full(n, -np.inf)
    winners = np.empty(n, dtype="i8")
    maximal = np.empty(n)
    for block_start in range(0, n, 97):
        high = min(block_start + 97, n)
        offsets = np.arange(block_start, n)[None, :] - np.arange(block_start, high)[:, None]
        logits = (f[block_start:high, 2:34] @ f[block_start:, 34:].T) / math.sqrt(32)
        logits += f[None, block_start:, 1] + prior[np.maximum(0, offsets)]
        logits[offsets < 0] = -np.inf
        logits -= logits.max(axis=1, keepdims=True)
        logits += a[block_start:high, None] - np.log(np.exp(logits).sum(axis=1, keepdims=True))
        winners[block_start:high] = block_start + 1 + logits.argmax(axis=1)
        maximal[block_start:high] = logits.max(axis=1)
        for begin, end in bounds:
            i, j = max(begin, block_start), min(end, high)
            if i >= j:
                continue
            tile = logits[i - block_start : j - block_start, : end - block_start]
            best = tile.max(axis=1)
            totals[i:j] = best + np.log(np.exp(tile - best[:, None]).sum(axis=1))
            peaks[i:j] = best
    mass = np.array([np.logaddexp.reduce(totals[i:j]) for i, j in bounds])
    peak = np.array([peaks[i:j].max() for i, j in bounds])
    i = int(maximal.argmax())
    j = int(winners[i])
    link = next((k for k, (a, b) in enumerate(bounds) if a <= i < j <= b), None)
    return mass, peak, (i, j), maximal[i], link


def payload(p, reply, i, j, z, seen):
    assert (i, j) == check.decode(reply["packet"]) == (reply["left"], reply["right"])
    assert reply["stop"] == "edge" and 0 <= i < j <= len(p)
    cells = p.cells[i:j]
    assert reply["picture"] == Folio(cells).fingerprint
    data = struct.pack("<I", len(cells)) + b"".join(
        struct.pack("<II", c.width, c.height) + c.rgba for c in cells
    )
    key = sha256(data).hexdigest()
    assert key == reply["rgba"] and z.read(key) == data
    seen.add(key)


def static(q, p, r, z, seen):
    bounds = r["bounds"]
    counts = []
    assert len(bounds) == len(r["regions"])
    stop = 0
    histogram = Counter(g.rgba for g in q.cells)
    for (i, j), out in zip(bounds, r["regions"], strict=True):
        assert i == stop
        stop = j + 1
        payload(p, out, i, j, z, seen)
        query = dict(histogram)
        count = 0
        for space in p.cells[i:j]:
            if query.get(space.rgba, 0) > 0:
                query[space.rgba] -= 1
                count += 1
        counts.append(count)
    assert counts == r["overlap"] and stop == len(p) + 1

    def order(vals):
        return np.argsort(-np.asarray(vals), kind="stable").tolist()

    assert r["ranks"] == dict(
        first=list(range(len(bounds))), longest=order([b - a for a, b in bounds]), overlap=order(counts)
    )


def main(pin):
    start = perf_counter()
    cg = cpu()
    if OUT.exists():
        raise FileExistsError(OUT)
    meta = run.sealed(pin)
    heads = {}
    for arm in run.ARMS:
        f = read(run.data.MATERIAL if arm == "parent" else run.data.HOME / f"{arm}.json")
        assert f["weights"] == sha(f["file"])
        with safe_open(f["file"], framework="numpy") as handle:
            v = handle.get_tensor("length")
        assert v.tolist() == meta["heads"][arm]
        heads[arm] = np.asarray(v, dtype=np.float64)
    rows = load_rows(run.PATH / run.FILES[1], meta["files"][run.FILES[1]])
    verified = Counter()
    seen = set()
    delta = 0.0
    with (run.PATH / run.FILES[0]).open("rb") as f, ZipFile(run.PATH / run.FILES[2]) as z:
        for k, ((info, q, p), r) in enumerate(zip(run.questions(meta["source"]), rows, strict=True)):
            # Successful WikiQA outputs store the overlap baseline here.
            # The exclusion flag only exists in the authenticated source ledger.
            if q is not None and info["section"] == "wiki":
                prior = info.pop("overlap")
                assert prior in (None, "window")
                verified["prior_window"] += int(bool(prior))
                assert isinstance(r["overlap"], list)
            assert all(r[key] == v for key, v in info.items())
            if q is None:
                assert r == info and p is None
                verified["missing"] += 1
                continue
            assert (r["question"], r["page"], r["sizes"]) == (
                q.fingerprint,
                p.fingerprint,
                [len(q), len(p)],
            )
            assert list(r["arms"]) == list(run.ARMS)
            wiki = r["section"] == "wiki"
            if wiki:
                static(q, p, r, z, seen)
                verified["regions"] += len(r["bounds"])
            n = len(p)
            for arm, y in r["arms"].items():
                if wiki:
                    rankings = {}
                    for name, pack in y["tape"].items():
                        source = check.plane(f, n, 66, pack["features"])
                        u, v, (i, j), winner, link = reduce_regions(source, heads[arm], r["bounds"])
                        payload(p, pack["free"], i, j, z, seen)
                        assert pack["containing"] == link
                        delta = max(
                            delta,
                            np.max(abs(u - pack["log_mass"])),
                            np.max(abs(v - pack["log_peak"])),
                            abs(winner - pack["free"]["log_probability"]),
                            abs(1 - np.exp(u).sum() - pack["outside"]),
                        )
                        if name == "question":
                            rankings["mass"], rankings["peak"] = u, v
                        else:
                            assert name == "erased"
                            rankings["erased"] = u
                        verified["free"] += 1
                        verified["pair_sums"] += len(u)
                        verified["ordered_pairs"] += n * (n + 1) // 2
                    rankings["lift"] = rankings["mass"] - rankings["erased"]
                    assert list(y["ranks"]) == list(run.METHODS)
                    for rule, values in rankings.items():
                        rank = np.argsort(-values, kind="stable").tolist()
                        assert rank == y["ranks"][rule], (k, arm, rule)
                        verified["region_returns"] += 1
                else:
                    source = check.plane(f, n, 66, y["features"])
                    _, scores, ends = check.exhaustive(source, heads[arm])
                    i = int(scores.argmax())
                    payload(p, y["free"], i, int(ends[i]), z, seen)
                    delta = max(delta, abs(scores[i] - y["free"]["log_probability"]))
                    verified["free"] += 1
                    verified["xquad_pairs"] += n * (n + 1) // 2
                assert delta < 1e-9 and math.isfinite(delta)
            if not (k + 1) % 256:
                print("checked", k + 1, float(delta), flush=True)
        assert not f.read(1) and seen == set(z.namelist()) and len(z.namelist()) == len(seen)
        verified["pictures"] = len(seen)
    assert k + 1 == 2676
    for key in ("missing", "regions", "free", "region_returns", "ordered_pairs", "pictures"):
        assert verified[key] == meta["totals"][key]
    write(
        OUT,
        dict(
            freeze=pin,
            code=sha(Path(__file__)),
            independent=sha(Path(check.__file__)),
            totals=verified,
            max_error=float(delta),
            cost=receipt(cg, start),
        ),
    )
    print(sha(OUT), verified, float(delta))


if __name__ == "__main__":
    main(*sys.argv[1:])
