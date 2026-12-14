"""Independently reconstruct the answer-blind evaluation roster and paired training cache."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from time import perf_counter
import sys

import numpy as np

from radial.stream_attention_transfer import positions
from research import emit_stream_parallel as run
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha

DOC = run.data.PUBLIC / "preflight.json"
HERE = "research/verify_stream_parallel_inputs.py"


def check_cache(reg):
    plan = run.train.plan
    signed = plan.verify(reg["compiled"])
    study = run.data.closed(reg["source"])
    r = plan.STORE
    index = np.fromfile(r / "roster", plan.INDEX)
    key = np.memmap(r / "index", "<u2", "r")
    tile = np.memmap(r / "layout", "u1", "r").reshape(-1, 18)
    truth = np.fromfile(r / "positions", "<u4")
    assert np.all(index["page"][::2] == index["page"][1::2])
    tests = Counter()
    cursor = 0
    for i, row in enumerate(run.data.rows(study, "training")):
        for t, view in enumerate(("original", "alternate")):
            n, m = len(row["question"]), len(row[view])
            info = index[2 * i + t]
            assert (info["keys"], info["question"], info["page"], info["old"]) == (cursor, n, m, i)
            selection = slice(cursor, cursor + n + m)
            assert key[selection].tolist() == row["question"] + row[view]
            j = int(info["start"])
            answers = truth[j : j + int(info["count"])]
            assert answers.tolist() == row["sites"]
            for location in answers.tolist():
                p, q = divmod(location, 96)
                assert 0 <= p <= p + q < m
                mask = slice(cursor + n + p, cursor + n + p + q + 1)
                assert key[mask].tolist() == row[view][p : p + q + 1]
            # Independent checks of all six leading layouts in each source
            # and a fixed sample through the rest. Every bitmap id is checked.
            if i % 67 == 0 or tests[row["corpus"]] < 6:
                assert np.array_equal(positions(key[selection].astype(np.int32), n), tile[selection])
                tests["layouts"] += 1
            cursor += n + m
            tests.update({row["corpus"]: 1, "sites": len(answers)})
    assert cursor == len(tile) == len(key)
    assert tests["sites"] == 2 * len(truth)
    en, _ = run.data.old.rows()
    order, stamp = plan.order(en, index)
    assert signed["curriculum"] == stamp
    start = 0
    for epoch in stamp["epochs"]:
        en_seen = []
        old_seen = []
        add_seen = []
        repeat = Counter()
        for which, size, x, y in order[start : start + epoch["steps"]]:
            if which == "en":
                assert (x == y).all() and not en[x]["task"].any()
                assert (en[x]["question"] + en[x]["page"] <= size).all()
                en_seen.extend(x)
            else:
                assert (which == "cmrc" and (x == y).all()) or which == "new"
                for slot, arm in enumerate((x, y)):
                    sites = run.train.interleave(arm)
                    assert (index["task"][sites] == (2 if slot and which == "new" else 1)).all()
                    assert (index[sites]["question"] + index[sites]["page"] <= size).all()
                    assert (index["start"][sites[::2]] == index["start"][sites[1::2]]).all()
                if which == "cmrc":
                    old_seen.extend(y)
                else:
                    repeat.update(x)
                    add_seen.extend(y)
        assert max(repeat.values()) <= plan.LIMIT and len(repeat) == epoch["rehearsed"]
        assert sorted(en_seen) == np.flatnonzero(en["task"] == 0).tolist()
        assert sorted(old_seen) == np.flatnonzero(index[::2]["task"] == 1).tolist()
        assert sorted(add_seen) == np.flatnonzero(index[::2]["task"] == 2).tolist()
        start += epoch["steps"]
    assert start == len(order)
    return dict(**tests, cells=cursor, epochs=plan.EPOCHS, batches=start)


def check_queries():
    unique = set()
    totals = Counter()
    cases = []
    key = sha256()
    base = {}
    for s, q, p in run.requests():
        k = s["section"], s["uid"], s["view"]
        assert k not in unique
        unique.add(k)
        totals[k[0]] += 1
        assert s["q_pixels"] == q.fingerprint and s["p_pixels"] == p.fingerprint
        key.update(bytes.fromhex(q.fingerprint) + bytes.fromhex(p.fingerprint))
        cases.append(s)
        if k[0] == "extra" and k[2] == "same" or k[0] == "development" and k[2] == "original":
            base[k[:2]] = s
        if k[0] == "altered" or k[0] == "development" and k[2] == "alternate":
            old = base["extra" if k[0] == "altered" else "development", k[1]]
            assert old["sizes"] == s["sizes"] and old["q_pixels"] == s["q_pixels"]
    assert run.digest(cases) == run.REQUESTS and totals == run.STUDIES
    support = run.support(cases)
    assert support == sum(sum(min(96, t) for t in range(1, s["sizes"][1] + 1)) for s in cases) * len(
        run.ARMS
    )
    return dict(
        measurements=len(cases),
        expected_replies=len(cases) * len(run.ARMS),
        legal_across_arms=support,
        original=run.REQUESTS,
        all_images=key.hexdigest(),
        sections=totals,
    )


def main(reg):
    root = cpu()
    start = perf_counter()
    if not __debug__ or not reg or sha(run.train.REG) != reg or DOC.exists():
        raise ValueError("Original registration required")
    meta = read(run.train.REG)
    assert meta == run.train.manifest(meta["compiled"])
    check = check_cache(meta)
    print("cache", check, flush=True)
    counts = check_queries()
    write(
        DOC,
        dict(
            registration=reg,
            training=check,
            queries=counts,
            code={k: sha(k) for k in [HERE, *run.CODE]},
            cost=receipt(root, start),
        ),
    )
    print("verified", sha(DOC), counts, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
