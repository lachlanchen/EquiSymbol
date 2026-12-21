"""Open no held labels. Check page, allocation, carrier and original image evidence."""

import math
import sys
from zipfile import ZipFile

import numpy as np
from equisymbol.visual_dialogue import ink, reading, amount_lens as m, occupancy
from research.visual_dialogue import responses
from . import emit as e, study as s
from .study import c


def get(z, seen, h):
    data = z.read(h + ".eqg")
    if c.digest(data) != h:
        raise ValueError("Packet changed")
    seen.add(h)
    return reading.opaque(data)


def compact(z, seen, method, r, page):
    paths = r["paths"]
    assert len(paths) == m.SITES and all(len(x) == 40 for x in paths)
    assert len(r["boxes"]) == m.SITES
    W, H = page.size
    for x, y, u, v in r["boxes"]:
        assert 0 <= x <= u <= W and 0 <= y <= v <= H
    logits = np.asarray(r["scores"], np.float64)
    assert logits.shape == (m.D, m.SITES + 1)
    assigned = occupancy.solve(logits[None], joint=method != "independent")[0].tolist()
    packets = r["packets"]
    used = set()
    readable = witnesses = absent = 0
    for f, key, idx in zip(r["fields"], m.NAMES, assigned, strict=True):
        assert f["name"] == key and f["site"] == idx
        amount = m.decode(paths[idx - 1]) if idx else "?"
        assert f["value"] == (amount or None)
        if amount:
            name = key + ".eqg"
            assert name == f["answer"]
            marks = get(z, seen, packets[name])
            assert marks == reading.spelled(amount)
            used.add(name)
            readable += 1
        else:
            assert f["answer"] is None
        supported = False
        if idx:
            x, y, u, v = r["boxes"][idx - 1]
            if x < u and y < v:
                name = key + "-source.eqg"
                assert name == f["witness"]
                native = get(z, seen, packets[name])
                assert len(native) == 1
                expected = page.crop((x, y, u, v)).convert("RGBA")
                got = native.cells[0].original()
                assert got.size == expected.size and got.tobytes() == expected.tobytes()
                supported = True
                used.add(name)
                witnesses += 1
        else:
            absent += 1
        if not supported:
            assert f["witness"] is None
        assert f["status"] == (
            "absent"
            if idx == 0
            else "complete"
            if amount and supported
            else "incomplete"
        )
    assert set(packets) == used
    return {
        "fields": m.D,
        "packets": len(used),
        "readable": readable,
        "witnesses": witnesses,
        "absent": absent,
    }


def general(z, seen, method, r):
    texts = 0
    for q, answer in zip(e.requests(method), r["passages"], strict=True):
        assert c.digest(q) == answer["question"] and answer["limit"] == e.CAPS[method]
        h, w = answer["grid"]
        if not (h > 0 and w > 0 and h * w <= 2560):
            raise ValueError("Unregistered page size")
        got = responses.replay(z, answer, seen)
        texts += int(got.complete)
    return {"replies": len(r["passages"]), "valid": texts}


def verify(name, source, pin, groups):
    methods = e.METHODS[name]
    record, b = s.linked("emit-" + name, pin)
    assert (
        record["count"] == 200
        and tuple(record["methods"]) == methods
        and record["source"] == source
    )
    p, a = e.files(name)
    ledger = c.consume(p, record["records"])
    seen = set()
    count = {k: 0 for k in methods}
    totals = {k: {} for k in methods}
    dur = {k: 0.0 for k in methods}
    i = 0
    with ZipFile(c.check(a, record["packets"])) as z:
        for fold in s.FOLDS:
            for row, raw in zip(groups[fold], s.pixels(fold), strict=True):
                example = next(ledger)
                assert all(row[k] == example[k] for k in row)
                assert row["source"] == c.digest(raw)
                columns = example["arms"]
                assert set(columns) == set(methods)
                page = ink.photo(raw)
                assert list(page.size) == row["size"] and row["rgb"] == ink.visual_hash(
                    page
                )
                assert tuple(example["order"]) == e.occasion(i, methods)
                for method in methods:
                    r = columns[method]
                    assert (
                        0 < r["decode_s"] < r["seconds"] < math.inf
                        and r["rgb"] == row["rgb"]
                    )
                    if name == "small":
                        got = compact(z, seen, method, r, page)
                        for key in ("paths", "boxes"):
                            assert r[key] == columns["independent"][key]
                        if method == "constrained":
                            assert r["scores"] == columns["independent"]["scores"]
                    else:
                        got = general(z, seen, method, r)
                    curr = totals[method]
                    for k, v in got.items():
                        curr[k] = curr.get(k, 0) + v
                    count[method] += 1
                    dur[method] += r["seconds"]
                i += 1
        assert len(z.namelist()) == len(seen) == record["members"]
        assert {h + ".eqg" for h in seen} == set(z.namelist())
    assert next(ledger, None) is None and all(x == 200 for x in count.values())
    assert all(
        math.isclose(record["total_s"][k], v, rel_tol=1e-13) for k, v in dur.items()
    )
    print(name, count, totals, flush=True)
    return b, dict(
        count=count,
        totals=totals,
        seconds=dur,
        members=len(seen),
        ledger=record["records"],
        archive=record["packets"],
    )


def closed(pin):
    """The protected join requires complete ledgers in both folds for both readers."""
    seal, b = s.linked("seal", pin)
    groups, base = s.groups("source", seal["source"])
    ledgers = {}
    for name, methods in e.METHODS.items():
        rec, tx = s.linked("emit-" + name, seal["receipts"][name])
        assert all(b[k] == v for k, v in tx.items())
        expected = seal["checks"][name]
        assert expected["count"] == {k: 200 for k in methods}
        assert (
            rec["records"] == expected["ledger"]
            and rec["packets"] == expected["archive"]
        )
        p, a = e.files(name)
        c.check(a, rec["packets"])
        cases = list(c.consume(p, rec["records"]))
        assert len(cases) == 200
        ledgers[name] = cases
    return groups, ledgers, b | base


def main(source, small, general):
    start, b = s.begin("seal")
    groups, more = s.groups("source", source)
    pins = dict(small=small, general=general)
    checks = {}
    for name, pin in pins.items():
        more0, checks[name] = verify(name, source, pin, groups)
        more.update(more0)
    s.finish("seal", start, b | more, source=source, receipts=pins, checks=checks)


if __name__ == "__main__":
    main(*sys.argv[1:])
