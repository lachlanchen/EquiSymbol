"""Recount the optical study from sealed identities, masks, probabilities and decisions.

No training, development tuning, re-cropping of ambiguous test pictures or
inference. This check deliberately does not import the scorer or emitter.
"""

from __future__ import annotations

import gzip
from hashlib import sha256
from time import perf_counter
import sys

import numpy as np
import orjson

from research.emit_stream_inline import cpu, receipt
from research.stream_open_sign_data import OUT, LOCAL, read, sha, verify, write
from research.stream_heritage import PUBLIC, TARGET, roster
from radial.glyph_sign import outline

DEST = OUT / "recount.json"


def checked(file, pin):
    if not pin or pin != sha(file):
        raise ValueError("Changed evidence")
    return read(file)


def bind(score, release):
    current = checked(OUT / "result.json", score)
    mounted = checked(OUT / "serving.json", release)
    first = checked(OUT / "choice.json", current["decision"])
    middle = checked(OUT / "calibration.json", current["calibration"])
    verify(current["source"])
    ledgers = {}
    for step, r in [("initial", first), ("deployment", middle), ("test", current)]:
        assert step == r["phase"] and sha("research/grade_stream_open_sign.py") == r["implementation"]
        statement = checked(OUT / (step + "-states.json"), r["states"])
        assert statement["fits"] == r["fits"]
        assert statement["implementation"] == sha("research/emit_stream_open_sign.py")
        for f, h in statement["files"].items():
            assert sha(LOCAL / f) == h
        for mode, h in r["fits"].items():
            assert h == current["fits"][mode]
            a = checked(OUT / (mode + ".json"), h)
            assert a["weights"] == sha(LOCAL / (mode + ".safetensors"))
        p = LOCAL / (step + "-observations.npz")
        assert sha(p) == r["ledger"]
        ledgers[step] = dict(np.load(p, allow_pickle=False))
    assert mounted["chosen"] == first["chosen"]
    return (first, middle, current), ledgers


def key(which, name):
    return sha256(("open-sign/" + str(843000 + which) + "/" + name).encode()).digest()


def new(name):
    return int.from_bytes(key(1, name), "big") % 5 == 0


def catalogue():
    alphabet = read(TARGET / "alphabet.json")
    table = {}
    fit = []
    for i, r in enumerate(roster("fit")):
        assert alphabet[r["label"]] == r["c"]
        table.setdefault(r["c"], []).append((key(2, r["shape"]), i, r["shape"]))
        fit.append(r["source"])
    for a in table.values():
        a.sort()
    names = sorted(table, key=lambda name: key(3, table[name][0][2]))
    ordered = [np.array([row for _, row, _ in table[name]]) for name in names]
    novel = np.array([new(c) for c in names])
    with np.load(LOCAL / "bank.npz") as stored:
        assert names == [alphabet[i] for i in stored["classes"]]
        assert np.array_equal(novel, stored["novel"])
        assert np.array_equal(np.concatenate(ordered), stored["items"])
        assert np.array_equal(np.diff(stored["offsets"]), [len(x) for x in ordered])
    assert len(fit) == 249524 and len(names) == 12480 and novel.sum() == 2477
    slots = list(np.flatnonzero(novel))
    groups = []
    while slots:
        k = 32 if len(slots) >= 48 else (len(slots) + 1) // 2 if len(slots) > 32 else len(slots)
        groups.append(np.array(slots[:k]))
        slots = slots[k:]
    return {s: i for i, s in enumerate(names)}, ordered, novel, groups, np.asarray(fit)


def precision(ids, good, allow, score, threshold, percent=None):
    if percent:
        by_score = {}
        for i in np.flatnonzero(allow):
            item = by_score.setdefault(float(score[i]), [0, 0])
            item[0] += int(good[i])
            item[1] += 1
        total = correct = 0
        limit = None
        for x in sorted(by_score, reverse=True):
            hits, n = by_score[x]
            correct += hits
            total += n
            if correct * 100 >= percent * total:
                limit = x
        assert limit == threshold
    approved = allow & (score >= threshold) if threshold is not None else np.zeros(len(ids), bool)
    assert np.array_equal(ids, approved)
    return dict(hits=int(good[approved].sum()), n=int(approved.sum()))


def repeat(a, b, tag, scope, observed):
    used = tag[scope]
    delta = (a.astype(int) - b.astype(int))[scope]
    allkeys = sorted(set(used))
    counts = {c: [0, 0] for c in allkeys}
    for row, d in zip(used, delta, strict=True):
        counts[row][0] += 1
        counts[row][1] += int(d)
    size, diffs = np.array([counts[c] for c in allkeys], np.int32).T
    g = np.random.Generator(np.random.PCG64(843004))
    r = []
    for _ in range(100):
        q = g.integers(0, len(size), (100, len(size)))
        r.extend(diffs[q].sum(1) / size[q].sum(1))
    obs = dict(
        current=int(a[scope].sum()),
        prior=int(b[scope].sum()),
        n=len(delta),
        labels=len(counts),
        gains=int(sum(delta == 1)),
        losses=int(sum(delta == -1)),
        delta=float(np.mean(delta)),
        bounds=np.percentile(r, [2.5, 97.5]).tolist(),
    )
    assert obs == observed
    return obs


def masks(part):
    a = np.fromfile(TARGET / (part + ".code"), np.uint8).reshape(-1, 128)
    with np.load(LOCAL / (part + "-physical.npz")) as c:
        for k, v in zip(c["rows"], c["canvas"], strict=True):
            a[k] = np.frombuffer(outline(v), np.uint8)
    return a


def dice(source, targets, idx, slots, examples, n, observed):
    # Integer pixel sums for every candidate drawing. Only the final comparison divides.
    b = np.unpackbits(targets[idx], axis=1).astype("f")
    scores = []
    for j in slots:
        a = np.unpackbits(source[examples[j][:n]], axis=1).astype("f")
        d = 2 * (b @ a.T) / np.maximum(b.sum(1)[:, None] + a.sum(1), 1)
        scores.append(d.max(axis=1))
    assert np.array_equal(slots[np.argmax(scores, axis=0)], observed[idx])


def normalized(x):
    x = x.astype(np.float64)
    return x / np.sqrt((x * x).sum(axis=1))[:, None]


def directions(x):
    # Extract component bits explicitly from the three byte planes.
    col = np.arange(128)
    idx = col // 8
    u = sum(((x[:, idx + i * 16].astype(np.int32) >> (col % 8)) & 1) << i for i in (0, 1, 2))
    return normalized(2 * u - 7)


def verify_top(query, refs, ids, expected):
    # BLAS- and precision-dependent reversals are counted. Recorded decisions stay fixed.
    drift = 0
    changed = 0
    touched = 0
    rerank = 0
    probs = []
    for h in range(0, len(query), 160):
        q = normalized(query[h : h + 160])
        scores = q @ refs[ids].T
        rows = np.arange(len(q))
        probs.extend(1 / np.exp(36 * (scores - scores.max(1)[:, None])).sum(1))
        lookup = np.full(len(refs), -1)
        lookup[ids] = np.arange(len(ids))
        for rank, labels in enumerate(expected[h : h + 160].T):
            pos = lookup[labels]
            assert min(pos) >= 0
            obs = scores[rows, pos]
            best = scores.argmax(axis=1)
            if rank == 0:
                changed += int(np.count_nonzero(best != pos))
            rerank += int(np.count_nonzero(best != pos))
            miss = scores[rows, best] - obs
            drift = max(drift, float(miss.max()))
            touched += len(obs)
            scores[rows, pos] = -np.inf
    assert drift < 4e-6
    return np.array(probs), dict(positions=touched, moved=rerank, top_changed=changed, largest_gap=drift)


def counts(row, hits, n):
    assert row["n"] == n and row["hits"] == hits


def certify_local(
    part, mode, meta, orig, case, src, rows, code, examples, new, groups, collections, truth
):
    y = truth
    q = rows["novel"]
    key = rows["identity"]
    data = case["measurements"][mode]
    v = np.load(LOCAL / (mode + "-" + part + ".npz"))["z"]
    z = np.load(LOCAL / (mode + "-supports.npy"), mmap_mode="r")
    table = np.load(LOCAL / (mode + "-dictionary.npz"))
    out = {}
    for n in [1, 5]:
        col = str(n)
        measures = data["examples"][col]
        name = mode + "_" + col + "_"
        plain = table["plain" + col]
        refs = directions(table["packed" + col])
        rec = {}
        for rank, ids in [("all", np.arange(len(new))), ("new", np.flatnonzero(new))]:
            for m, r in [("packed", refs), ("plain", plain.astype(float))]:
                expected = rows[name + m + "_" + rank]
                _, rec[rank + "_" + m] = verify_top(v, r, ids, expected)
        local = rows[name + "packed_local"]
        actual = rows[name + "packed_all"]
        allhits = actual[:, 0] == y
        old = (y >= 0) & ~q
        oldscan = rows[mode + "_original"]
        _, rec["before"] = verify_top(v, refs, np.flatnonzero(~new), oldscan)
        lost = int(np.count_nonzero((oldscan[:, 0] == y) & ~allhits & old))
        false = int(np.count_nonzero(new[actual[:, 0]] & old))
        assert not np.any(old & (oldscan[:, 0] != y) & allhits)
        assert lost == measures["old_losses"] and false == measures["false_additions_on_old"]
        assert measures["new_called_old"] == int(np.count_nonzero(~new[actual[:, 0]] & q))
        assert measures["unavailable_called_new"] == int(np.count_nonzero(new[actual[:, 0]] & (y == -1)))
        right = local[:, 0] == y
        swapped = rows[name + "packed_exchange"]
        max_gap = 0.0
        moved = unknown = 0
        for k, slots in enumerate(groups):
            idx = np.flatnonzero(np.isin(y, slots))
            assert np.array_equal(idx, np.flatnonzero(rows["group"] == k))
            if not len(idx):
                continue
            p, report = verify_top(v[idx], refs, slots, local[idx])
            moved += report["top_changed"]
            max_gap = max(max_gap, float(np.max(np.abs(p - rows[name + "packed_confidence"][idx]))))
            dice(src, code, idx, slots, examples, n, rows[name + "dice_local"])
            other = []
            for j, i in enumerate(idx):
                match = y[i]
                after = np.r_[idx[j + 1 :], idx[:j]]
                eligible = after[y[after] != match]
                if len(eligible):
                    assert rows["donor"][i] == eligible[0] and rows["fallback"][i] == -1
                    other.append(v[eligible[0]])
                else:
                    dest = slots[(list(slots).index(match) + 1) % len(slots)]
                    ref = examples[dest][0]
                    assert rows["fallback"][i] == ref and rows["donor"][i] == -1
                    other.append(z[ref])
                    unknown += 1
                assert rows["across" + col][i] == all(
                    meta[i]["source"] != collections[m] for m in examples[match][:n]
                )
            verify_top(np.stack(other), refs, slots, swapped[idx, None])
        assert max_gap < 2e-5
        for m, w in [("all", allhits), ("new", rows[name + "packed_new"][:, 0] == y), ("local", right)]:
            for label, scope in [("overall", q), ("cross_collection", rows["across" + col])]:
                if scope.any():
                    repeat(w, rows[name + "dice_" + m] == y, key, scope, measures["dice"][m][label])
        counts(measures["new_labels"], int(allhits[q].sum()), int(q.sum()))
        counts(measures["all_labels"], int(allhits.sum()), len(y))
        counts(measures["exchanged_local"], int((swapped[q] == y[q]).sum()), int(q.sum()))
        assert np.allclose(np.linalg.norm(plain, axis=1), 1, atol=1.0e-5)
        totals = np.stack([normalized(z[examples[s][:n]]).sum(axis=0) for s in np.flatnonzero(new)])
        err = float(np.max(abs(plain[new] - normalized(totals))))
        assert err < 1e-6
        out[col] = dict(
            local=int(right[q].sum()),
            foreign=int((swapped[q] == y[q]).sum()),
            novel_full=int(allhits[q].sum()),
            confidence_gap=max_gap,
            top_moved=moved,
            backup=unknown,
            center_gap=err,
            old_lost=lost,
            old_called_new=false,
            checks=rec,
        )
        if n == 5:
            threshold = orig["measurements"][mode]["local"]["threshold"]
            assert threshold == data["local"]["threshold"]
            t = precision(
                rows[name + "local_accepted"],
                right,
                q,
                rows[name + "packed_confidence"],
                threshold,
                92 if part == "dev" else None,
            )
            counts(data["local"]["labeled"], **t)
            out[col]["accepted"] = t
    return out


def certify_global(part, case, middle, meta, rows, truth):
    samples = np.load(LOCAL / ("all-" + part + ".npz"))
    table = np.load(LOCAL / "all-dictionary.npz")
    expected = rows["full_packed"]
    prob, report = verify_top(samples["z"], directions(table["packedfull"]), np.arange(12480), expected)
    _, dense = verify_top(
        samples["z"], table["plainfull"].astype(float), np.arange(12480), rows["full_plain"]
    )
    g = samples["kind"].astype(float)
    e = np.exp(g - g.max(axis=1)[:, None])
    a = prob * (1 - e[:, 7:].sum(axis=1) / e.sum(axis=1))
    resulting = float(np.max(np.abs(a - rows["full_prob"])))
    assert resulting < 2e-5 and np.array_equal(rows["full_kind"], np.argmax(g, 1))
    archived = checked(
        PUBLIC / (part + ".json"),
        {
            "dev": "9193256ff6aaf9ed7919ad191369db5c01565795c630ca062fcc8e7cdce4171c",
            "test": "26ab48058d50c21e4ac46cc2a0b7aec4951e27513ffee8c132778e3c12bcef49",
        }[part],
    )
    assert archived["grades"] == sha(TARGET / (part + "-grades.jsonl.gz"))
    with gzip.open(TARGET / (part + "-grades.jsonl.gz"), "rb") as f:
        history = archived["history"]
        assert len(meta) == history["n"]
        old = []
        for u in meta:
            r = orjson.loads(next(f))
            assert u["sha"] == r["source"] and r["target"] == u["c"]
            old.append(u["c"] == r["labels"][0])
        assert sum(old) == history["first"]
        # The grade file appends the five routing controls after the drawings.
        # Check them separately so neither a surplus nor a missing row can pass.
        controls = {key: dict(total=0, false_route=0, print_or_group=0) for key in archived["negatives"]}
        for raw in f:
            r = orjson.loads(raw)
            assert "known" not in r
            entry = controls[r["tag"]]
            entry["total"] += 1
            entry["false_route"] += int(r["accept"])
            entry["print_or_group"] += int(r["cls"] >= 7)
        assert controls == archived["negatives"]
    old = np.array(old)
    assert np.array_equal(old, rows["predecessor"])
    exact = expected[:, 0] == truth
    info = case["all"]
    counts(info["overall"], int(exact.sum()), len(exact))
    cutoff = middle["all"]["retained"]["threshold"]
    assert cutoff == info["retained"]["threshold"]
    call = precision(
        rows["full_retained"],
        exact,
        g.argmax(1) < 7,
        rows["full_prob"],
        cutoff,
        95 if part == "dev" else None,
    )
    counts(info["retained"]["labeled"], **call)
    mistakes = int((rows["full_retained"] & (truth == -1)).sum())
    assert mistakes == info["retained_unavailable"]
    diff = repeat(exact, old, rows["identity"], np.ones(len(exact), bool), info["versus_predecessor"])
    return dict(
        packed=report,
        dense=dense,
        confidence_gap=resulting,
        earlier_controls=controls,
        retained=call,
        absent=mistakes,
        difference=diff,
    )


def run(score, release):
    t = perf_counter()
    cg = cpu()
    if DEST.exists() or not __debug__:
        raise ValueError("Use the first complete verification")
    (first, middle, final), logs = bind(score, release)
    names, ordered, novel, groups, collections = catalogue()
    src = masks("fit")
    evidence = {}
    for part in ["dev", "test"]:
        meta = list(roster(part))
        truth = np.array([names.get(r["c"], -1) for r in meta])
        family = {}
        cluster = np.array([family.setdefault(u["c"], len(family)) for u in meta])
        code = masks(part)
        sub = logs["initial" if part == "dev" else "test"]
        full = logs["deployment" if part == "dev" else "test"]
        for ledger in (sub, full):
            assert np.array_equal(cluster, ledger["identity"])
            assert np.array_equal(truth, ledger["label"])
            assert np.array_equal(truth < 0, ledger["missing"])
            assert np.array_equal([new(r["c"]) for r in meta], ledger["reserved"])
            assert np.array_equal(ledger["novel"], (truth >= 0) & novel[truth])
        evidence[part] = {}
        results = first if part == "dev" else final
        for arm in ["ordinary", "paired"]:
            v = certify_local(
                part,
                arm,
                meta,
                first,
                results,
                src,
                sub,
                code,
                ordered,
                novel,
                groups,
                collections,
                truth,
            )
            evidence[part][arm] = v
            print(part, arm, v["5"]["local"], v["5"]["accepted"], flush=True)
        for n in ("1", "5"):
            for mode in ("all", "new", "local"):

                def hits(m):
                    return sub[m + "_" + n + "_packed_" + mode][:, 0] == truth

                repeat(
                    hits("paired"), hits("ordinary"), cluster, sub["novel"], results["effects"][n][mode]
                )
        v = certify_global(part, middle if part == "dev" else final, middle, meta, full, truth)
        evidence[part]["all"] = v
        print(part, "all", v["retained"], flush=True)
    chosen = max(("ordinary", "paired"), key=lambda q: evidence["dev"][q]["5"]["novel_full"])
    assert first["chosen"] == chosen == final["outcome"]["selected_on_dev"]
    cost = receipt(cg, t)
    assert cost["swap_bytes"] == 0
    write(
        DEST,
        dict(
            score=score,
            release=release,
            program=sha("research/audit_stream_open_sign.py"),
            chosen=chosen,
            evidence=evidence,
            cost=cost,
        ),
    )
    print("verified", sha(DEST), cost, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
