"""Reopen every stream and address before a reference answer may enter."""

from collections import Counter
from functools import lru_cache
from io import BytesIO
import math
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

from research.turn_memory import seal as prev
from . import emit as e, study as s
from .study import c


def runs(pins):
    result = {}
    initial = None
    for arm in e.POLICIES:
        d = s.read("read-" + arm, pins[arm])
        assert d["arm"] == arm and d["cuts"] == e.cuts()
        if initial is None:
            initial = (d["preflight"], d["parents"], d["roster"])
            cohort, refs, bind = e.materials(initial[0], initial[1])
            c.verify(bind)
            assert cohort == initial[2]
        assert initial == (d["preflight"], d["parents"], d["roster"])
        assert d["weights"] == refs[arm]
        assert set(d["profile"]) == set(e.modes(arm))
        assert set(d["files"]) == {
            d["stage"] + "/" + k
            for k in ["packets.zip", *(q + ".gz" for q in e.modes(arm))]
        }
        for k in d["files"]:
            s.file(d, k)
        result[arm] = d
    return result


def rows(doc, mode):
    return s.rows(doc, doc["stage"] + "/" + mode + ".gz")


def compare(left, right):
    assert (
        math.isfinite(left)
        and math.isfinite(right)
        and math.isclose(left, right, rel_tol=3e-10, abs_tol=1e-13)
    )


def decision(doc, r, read):
    q, n = r["context"], r["n"]
    plan = e.u.t.ws.m.windows(n, q)
    assert len(plan) == len(r["views"])
    if doc["arm"] == "joint":
        z = e.u.t.ws.m.combine(plan, q, r["views"])
        assert r["reject"] == (z.log_odds < doc["cuts"][z.language])
        assert (r["start"], r["stop"], r["word"], r["bank_mass"]) == (
            z.left,
            z.right,
            None,
            None,
        )
        compare(z.probability, r["probability"])
        return 0
    # Recreate the untransformed bank scores by removing the one local
    # route, and put it back once AFTER summing in probability space.
    atoms = []
    weights = []
    for w, (k, h) in zip(plan, r["views"], strict=True):
        head = np.frombuffer(read(k), "<f8")
        cols = np.frombuffer(read(h), "<f4").reshape(w.stop - w.first, 4).astype("f8")
        assert (
            head.shape == (e.u.t.EXTRAS,)
            and np.isfinite(head).all()
            and np.isfinite(cols).all()
        )
        assert np.all(head[9:] == 0)
        delta = head[1 + s.UNKNOWN]
        assert delta > 0
        raw = np.delete(head[1:9], s.UNKNOWN)
        assert np.array_equal(raw, raw.astype("f4"))
        original = math.log(math.expm1(delta))
        assert np.isfinite(original)
        compare(original, float(np.float32(original)))
        base = head[1:9].copy()
        base[s.UNKNOWN] = original
        risk = (w.stop - w.first) / n
        weights.append(np.exp(base) * risk)
        valid = cols[:, 3]
        assert np.all((valid >= 0) & (valid < 96) & (np.floor(valid) == valid))
        assert np.all(valid + np.arange(w.first, w.stop) < w.end)
        assert (
            np.all(cols[:, 2] <= cols[:, 1] + 1e-5)
            and abs(np.exp(cols[:, 1]).sum() - 1) < 1e-4
        )
        loc = cols[:, 1:3]
        atoms.append((np.exp(loc) * (risk * math.exp(head[0])), valid))
    names = np.stack(weights).sum(0)
    names[s.UNKNOWN] += 1
    value = np.concatenate([a for a, b in atoms], axis=0)
    norm = value[:, 0].sum() + names.sum()
    assert norm > 1 and np.isfinite(norm)
    endpoint = np.concatenate([b for a, b in atoms])
    scores = np.concatenate((value[:, 1], names))
    winner = int(scores.argmax())
    if winner < n:
        assert (r["start"], r["stop"], r["word"]) == (
            winner,
            winner + int(endpoint[winner]) + 1,
            None,
        )
    else:
        assert (r["start"], r["stop"], r["word"]) == (None, None, winner - n)
    compare(min(1.0, float(scores[winner] / norm)), r["probability"])
    compare(names.sum() / norm, r["bank_mass"])
    assert r["reject"] == (winner == n + s.UNKNOWN)
    alt = names.copy()
    alt[s.UNKNOWN] -= 1
    return int(winner != int(np.concatenate((value[:, 1], alt)).argmax()))


def inspect(doc, register):
    inventory = set()
    outcomes = {}
    token = prev.lexicon()
    source = {}
    parent = doc["arm"] == "joint"
    with ZipFile(s.file(doc, doc["stage"] + "/packets.zip")) as store:

        def read(k):
            raw = store.read(k)
            assert c.digest(raw) == k
            inventory.add(k)
            return raw

        @lru_cache(maxsize=96)
        def get(k):
            return prev.Carrier.receive(token, read(k))

        for v in e.modes(doc["arm"]):
            note = Counter()
            pos = iter(rows(doc, v))
            total = 0.0
            for i, j, scope, linked, image, requests in e.cases(doc["roster"], v):
                media = c.digest(image) if image is not None else None
                last = crop = marks = seen = None
                turn = 0
                note["pages"] += 1
                for n, query in enumerate(requests):
                    row = next(pos)
                    assert (
                        row["mode"],
                        row["i"],
                        row["source"],
                        row["scope"],
                        row["media"],
                        row["turn"],
                        row["query"],
                    ) == (v, i, j, scope, media, n, c.digest(query))
                    assert row["capture"] >= 0 and row["elapsed"] >= 0
                    assert not n or row["capture"] == 0
                    if n == 0:
                        size = row["n"]
                    assert size == row["n"]
                    total += row["capture"] + row["elapsed"]
                    note["turns"] += 1
                    if v not in e.EXTRA:
                        source[v, i, n] = (
                            row["media"],
                            row["query"],
                            row["n"],
                            row.get("optical"),
                        )
                    if row["failure"] is not None:
                        assert row["failure"] == "printer" or row["failure"].startswith(
                            ("query/", "source/")
                        )
                        assert not set(prev.FINAL).intersection(row)
                        note["failure"] += 1
                        turn = 0
                        last = None
                        continue
                    assert (
                        row["elapsed"] > 0
                        and 1 <= size <= 4096
                        and 1 <= row["question"] <= 256
                    )
                    if isinstance(query, str):
                        assert row["question"] == len(query)
                    if not linked:
                        turn = 0
                        last = None
                    history = (
                        not parent and last is not None and last + row["question"] < 256
                    )
                    assert row["ordinal"] == turn + 1 and row["history"] == history
                    assert row["context"] == row["question"] + (
                        last + 1 if history else 0
                    )
                    if crop is None:
                        with Image.open(BytesIO(image)) as page:
                            crop = page.convert("RGBA")
                        seen = row["optical"]
                        marks = prev.matrix(read(seen), size, crop, register)
                        note["observed_marks"] += size
                    assert seen == row["optical"]
                    note["delivered_marks"] += prev.pixels(
                        row, get, doc["weights"]["bank"], register, None, crop, marks
                    )
                    note["unit_changed"] += decision(doc, row, read)
                    note[row["kind"]] += 1
                    note["views"] += len(row["views"])
                    for k in ("reject", "history", "unreadable"):
                        note[k] += int(bool(row[k]))
                    last = row["question"]
                    turn += 1
                if note["pages"] % 100 == 0:
                    print(doc["arm"], v, note["pages"], note["turns"], flush=True)
            assert next(pos, None) is None
            info = doc["profile"][v]
            compare(info["total"], total)
            assert note["pages"] == info["pages"] and note["turns"] == info["questions"]
            for k in ("quote", "bank", "reject", "history", "failure", "unreadable"):
                assert note[k] == info["counts"].get(k, 0)
            outcomes[v] = dict(note)
        assert len(inventory) == doc["unique"] == len(store.namelist())
        assert (
            set(store.namelist()) == inventory
            and sum(x.file_size for x in store.infolist()) == doc["raw"]
        )
    return outcomes, source


def main(*pins):
    assert __debug__
    t, b = s.begin(
        "seal",
        *e.dependencies(),
        s.R / "seal.py",
        e.prior.s.R / "seal.py",
        "equisymbol/optics.py",
        *[s.path("read-" + a) for a in e.POLICIES],
    )
    signatures = dict(zip(e.POLICIES, pins, strict=True))
    all_runs = runs(signatures)
    register = prev.BookInput("trained").stream(" ").blind().cells + prev.press().cells
    audit = {}
    keys = {}
    for k, d in all_runs.items():
        audit[k], keys[k] = inspect(d, register)
    a, both, base = keys["tagged"], keys["shared"], keys["joint"]
    assert set(a) == set(both) and set(base) == {k for k in a if k[0] != "alone"}
    for k, rec in a.items():
        assert both[k][:3] == rec[:3]
        values = [rec, both[k]]
        if k in base:
            assert base[k][:3] == rec[:3]
            values.append(base[k])
        assert len({v[3] for v in values if v[3] is not None}) <= 1
    s.finish(
        "seal",
        t,
        b,
        runs=signatures,
        verified=True,
        audit=audit,
        requests=sum(w["turns"] for r in audit.values() for w in r.values()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
