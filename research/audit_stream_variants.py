"""Independent parsing of bit planes, variant votes, missing labels and family intervals."""

import sys
import struct
from time import perf_counter
import numpy as np

from research import fit_stream_variants as fit
from research import grade_stream_variants as grade
from research.emit_stream_inline import cpu, receipt
from research.stream_open_sign_data import sha, read, write, LOCAL, TARGET
from research.stream_heritage import roster
from radial.glyph_sign import PRINT

RESULT = fit.SOURCE / "recount.json"


def normalized(a):
    b = a.astype("f")
    return (b / np.sqrt(np.sum(b * b, axis=1))[:, None]).astype("d")


def read_table(name, widths):
    blob = (fit.FILES / (name + ".eqv")).read_bytes()
    ident, n, m, k = struct.unpack_from("<8sIII", blob)
    assert (ident, n, m) == (b"EQVVAR01", 12480, 851)
    sizes = np.frombuffer(blob, dtype="u1", offset=20, count=n)
    weights = np.frombuffer(blob, dtype="<u2", offset=20 + n, count=k).astype("d")
    groups = np.repeat(np.arange(n), sizes)
    assert np.array_equal(np.bincount(groups, weights), widths)
    start = 20 + n + 2 * k
    bits = np.frombuffer(blob, dtype="u1", offset=start, count=k * 48).reshape(k, 3, 16)
    # Read by coordinate, with a separate integer expression for each bit.
    values = np.empty((k, 128), np.int8)
    for j in range(128):
        v = (bits[:, :, j // 8] >> (j % 8)) & 1
        values[:, j] = 2 * v[:, 0].astype("i") + 4 * v[:, 1] + 8 * v[:, 2] - 7
    trained = np.frombuffer(blob, dtype="i1", offset=start + k * 48).reshape(n + m, 128)
    return groups, weights / widths[groups], normalized(values), normalized(trained)


def check_scores(part, expected, tables, choice, threshold):
    z = np.load(LOCAL / ("all-" + part + ".npz"))
    directions = normalized(z["z"])
    kinds = z["kind"].astype("d")
    q = np.exp(kinds - np.max(kinds, axis=1)[:, None])
    history = q[:, :PRINT].sum(1) / q.sum(1)
    seen = np.argmax(kinds, axis=1) < PRINT
    s = threshold["scale"]
    records = []
    mismatch = np.zeros(9, dtype=int)
    for a in range(0, len(directions), 88):
        pos = slice(a, a + 88)
        x = directions[pos]
        classifiers = x @ tables[0][-1].T
        v = classifiers[:, :12480]
        answers = []
        for j, (address, w, c, _) in enumerate(tables):
            vote = w * np.exp((x @ c.T) * 36)
            pooled = np.stack([np.bincount(address, weights=row) for row in vote])
            for u in range(5 - j):
                score = (u * v + (4 - u) * (np.log(pooled) / 36)) / 4
                answers.append(score.argmax(1))
                if (choice["mode"], choice["classifier"]) == (("one", "many")[j], u / 4):
                    high = np.max(score, axis=1)
                    top = np.argmax(score, axis=1)
                    norm = np.exp(s * score).sum(1)
                    if threshold["printed"]:
                        norm += np.exp(s * classifiers[:, 12480:]).sum(1)
                    if threshold["absent"] is not None:
                        norm += 12480 * np.exp(s * threshold["absent"])
                    probs = history[pos] * np.exp(s * high) / norm
                    eligible = seen[pos] & ((score == high[:, None]).sum(axis=1) == 1)
                    records.append((top, probs, eligible))
        mismatch += (np.stack(answers) != expected["rank"][:, pos]).sum(1)
    assert not mismatch.any(), (part, mismatch)
    slots, probs, ok = [np.concatenate(r) for r in zip(*records, strict=True)]
    assert np.array_equal(slots, expected["slot"])
    if part == "test":
        assert np.array_equal(expected["eligible"], ok)
        error = np.max(np.abs(probs - expected["p"]))
        assert error < 1e-11, error
        boundary = threshold["threshold"]
        keep = (ok & (probs >= boundary)) if boundary is not None else np.zeros_like(ok)
        assert np.array_equal(keep, expected["keep"])
        print("test maximum probability difference", float(error), flush=True)
    else:
        error = None
    return slots, probs, ok, error


def labels(part):
    weights = np.load(fit.prior.emit.BASE)["classes"]
    slot = {v: i for i, v in enumerate(weights)}
    r = list(roster(part))
    return (
        np.array([slot.get(row["label"], -1) for row in r]),
        np.array([row["source"] for row in r]),
        np.array([row["label"] for row in r]),
    )


def check_dev(expected, tables, q):
    slot, p, ok, _ = check_scores("dev", expected, tables, q["selected"], q["confidence"]["rule"])
    truth, _, _ = labels("dev")
    wins = (expected["rank"] == truth).sum(1)
    assert wins.tolist() == [r["hits"] for r in q["scores"]]
    assert q["scores"][np.argmax(wins)]["choice"] == q["selected"]
    selected = max(q["alternatives"], key=lambda x: (x["accepted"], x["correct"], -x["missing"]))
    assert selected == q["confidence"]
    cutoff = selected["rule"]["threshold"]
    if cutoff is not None:
        assert abs(cutoff - np.sort(p[ok])[-selected["accepted"]]) < 1e-11
        chosen = np.argsort(np.where(ok, -p, np.inf))[: selected["accepted"]]
        assert int((truth[chosen] < 0).sum()) == selected["missing"]
        assert int((truth[chosen] == slot[chosen]).sum()) == selected["correct"]
    return len(slot)


def paired(details, truth, group, scope, methods):
    # The registered bootstrap indexes identities in order of first appearance.
    names = list(details["paired"])
    ids = {v: i for i, v in enumerate(dict.fromkeys(group))}
    ix = np.array([ids[k] for k in group[scope]])
    _, local = np.unique(ix, return_inverse=True)
    changes = []
    for name in names:
        result = details["paired"][name]
        a, b = (v[scope] for v in methods[name])
        assert [int(k.sum()) for k in (a, b, a & ~b, b & ~a)] == [
            result[k] for k in ("current", "prior", "gains", "losses")
        ]
        changes.append(a.astype(int) - b.astype(int))
    size = np.bincount(local)
    mat = np.stack([np.bincount(local, c).astype(int) for c in changes], axis=1)
    gen = np.random.default_rng(849701)
    values = []
    for _ in range(10000):
        mult = np.bincount(gen.integers(0, len(size), len(size)), minlength=len(size))
        values.append((mult @ mat) / (mult @ size))
    for key, limits in zip(names, np.percentile(values, [2.5, 97.5], axis=0).T, strict=True):
        assert np.allclose(limits, details["paired"][key]["interval"], atol=1e-15, rtol=0)
    return len(names)


def audit(pin):
    started = perf_counter()
    job = cpu()
    assert __debug__ and sha(grade.RESULT) == pin and not RESULT.exists()
    reading = read(grade.RESULT)
    assert sha(grade.SEAL) == reading["freeze"] and sha(fit.FIT) == reading["fit"]
    record = read(grade.SEAL)
    assert sha(grade.LOG) == record["ledger"] and record["fit"] == reading["fit"]
    fit.restore(reading["fit"])
    q = read(fit.FIT)
    bank = fit.original("dev")
    fit.original("test")
    sizes = np.diff(bank["offsets"])
    tables = [read_table(a, sizes) for a in ("one", "many")]
    assert np.array_equal(tables[0][-1], tables[1][-1])
    dev = check_dev(np.load(fit.FILES / "dev.npz"), tables, q)
    print("dev", dev, flush=True)
    log = np.load(grade.LOG)
    slot, _, _, error = check_scores("test", log, tables, q["selected"], q["confidence"]["rule"])
    truth, source, actual = labels("test")
    tags = np.array([r["c"] for r in roster("test")])
    assert len(set(tags)) == reading["all"]["paired"]["earlier"]["labels"]
    correct = truth == slot
    keep = log["keep"]
    old = LOCAL / "test-observations.npz"
    assert sha(old) == read(fit.OUT / "result.json")["ledger"]
    earlier = np.load(old)
    probability = TARGET / "selective" / "outputs.npz"
    assert sha(probability) == read(grade.PUBLIC / "selective" / "freeze.json")["ledger"]
    previously = np.load(probability)["direct"]
    methods = {
        k: (correct, truth == log["rank"][i])
        for k, i in (("single", 0), ("multiple", 5), ("classifier", 4))
    }
    methods.update(
        earlier=(correct, earlier["predecessor"]),
        plain=(correct, earlier["full_plain"][:, 0] == truth),
        packed=(correct, earlier["full_packed"][:, 0] == truth),
        unrestricted=(correct, earlier["full_temporary"][:, 0] == actual),
        accepted_correct=(correct & keep, earlier["predecessor"] & previously),
    )
    howmany = 0
    for area, scope in [("all", np.ones(len(tags), bool))] + [
        (v, source == v) for v in reading["by_source"]
    ]:
        out = reading["all"] if area == "all" else reading["by_source"][area]
        howmany += paired(out, truth, tags, scope, methods)
        a = scope & keep
        for key, sub in {
            "n": scope,
            "forced": correct & scope,
            "accepted": a,
            "correct": correct & a,
            "wrong": (~correct) & a,
            "missing": (truth < 0) & scope,
            "false_unseen": (truth < 0) & a,
        }.items():
            assert np.sum(sub) == out["scores"][key]
    write(
        RESULT,
        dict(
            result=pin,
            implementation=sha(__file__),
            development=dev,
            test=len(tags),
            direction_bytes=[int(x[2].shape[0] * 48) for x in tables],
            rank_checks=9 * (len(tags) + dev),
            probability_error=float(error),
            intervals=howmany,
            cost=receipt(job, started),
        ),
    )
    print(sha(RESULT), flush=True)


if __name__ == "__main__":
    audit(sys.argv[1])
