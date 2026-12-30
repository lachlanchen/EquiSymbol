"""Original-source replay before a single target comparison."""

from collections import Counter
from functools import lru_cache
from io import BytesIO
import sys
from zipfile import ZipFile

from PIL import Image
from research.turn_memory import seal as prev
from research.shared_turns.seal import decision, compare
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
        s.previous.R / "seal.py",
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
    for d in keys.values():
        assert set(d) == set(keys["warm"])
    for slot in keys["warm"]:
        entries = [batch[slot] for batch in keys.values()]
        assert all(y[:3] == entries[0][:3] for y in entries)
        assert len({y[3] for y in entries if y[3] is not None}) <= 1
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
