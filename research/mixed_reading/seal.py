"""Require ten complete streams, including per-request failures, before grades."""

import sys
from collections import Counter
from zipfile import ZipFile
from . import sources as s
from . import collect as m
from .sources import E, W, R, c
from research.visual_dialogue import responses


def panel_rows(pin):
    meta = s.verified("sources", pin)
    entries = list(c.consume(s.INDEX, meta["ledger"]))
    assert len(entries) == meta["total"]["enrolled"] == 487
    assert len({v["id"] for v in entries}) == len(entries)
    c.check(s.ARCHIVE, meta["archive"])
    return entries


def outputs(arm, condition, pin, src, entries, *, replay=True):
    part = m.pack(arm, condition)
    data = s.verified(part, pin)
    assert (
        data["arm"] == arm and data["condition"] == condition and data["panel"] == src
    )
    assert data["bindings"][str(E / "sources.json")] == src
    folder = W / part
    pixels, ledger = "pixels.zip", "answers.jsonl.gz"
    assert set(data["files"]) == {ledger, pixels}
    rows = list(c.consume(folder / ledger, data["files"][ledger]))
    assert m.report(rows) == data["summary"]
    events = set()
    with ZipFile(c.check(folder / pixels, data["files"][pixels])) as z:
        for item, r in zip(entries, rows, strict=True):
            target = item["donor" if condition == "donor" else "original"]
            assert (r["id"], r["condition"], r["limit"], r["request"]) == (
                item["id"],
                condition,
                m.LIMIT,
                target.get("sha"),
            )
            if r["status"] == "emitted":
                assert target["status"] == "ok"
                if replay:
                    responses.replay(z, r, events)
                a = r["proof"]
                v = r["view"]
                assert v["pictures"] == [g["n"] for g in a["planes"]]
                assert 0 < sum(v["pictures"]) <= min(1536, v["positions"])
                assert r["first_s"] <= r["wall_s"] and r["generation_s"] > 0
                if v["route"] in ("inline", "front"):
                    assert len(v["pictures"]) == len(item["slots"])
                else:
                    assert v["route"] in ("compact", "large")
            elif r["status"] == "no_packet":
                assert target["status"] != "ok"
            else:
                assert (
                    r["status"] == "unprojectable"
                    and "detail" in r
                    and target["status"] == "ok"
                )
        if replay:
            assert len(z.infolist()) == len(events)
    return rows, data


def compatible(series):
    """Identify reordering at equal cost, keeping genuine no-ops in the study."""
    total = Counter()
    for side, front, exchange in zip(
        series["inline"], series["front"], series["donor"], strict=True
    ):
        a, b, d = (row.get("proof") for row in (side, front, exchange))
        assert (a is None) == (b is None)
        if not a:
            total["unavailable"] += 1
            continue
        assert a["planes"] == b["planes"] and a["writing"] == b["writing"]
        assert side["view"]["positions"] == front["view"]["positions"]
        total["matched_projection"] += 1
        total["order_changed" if a["ids"] != b["ids"] else "same_order"] += 1
        if d and exchange["view"]["route"] == side["view"]["route"] == "inline":
            assert d["writing"] == a["writing"]
            total["changed_image" if d["planes"] != a["planes"] else "same_image"] += 1
    return total


def name(arm, mode):
    return f"{arm}/{mode}"


def read(src, manifest, *, replay):
    names = [name(a, b) for a in s.READERS for b in s.METHODS]
    if set(names) != set(manifest) or len(set(manifest.values())) != len(names):
        raise ValueError("Require both complete five-way releases")
    entries = panel_rows(src)
    both = {}
    summaries = {}
    models = set()
    for arm in s.READERS:
        series = {}
        for mode in s.METHODS:
            rows, provenance = outputs(
                arm, mode, manifest[name(arm, mode)], src, entries, replay=replay
            )
            series[mode] = rows
            models.add((provenance["adapter"], provenance["gpu"]["base"]))
            if replay:
                print(arm, mode, len(rows), flush=True)
        summaries[arm] = compatible(series)
        both[arm] = series
    assert len(models) == 1
    for mode in s.METHODS:
        for a, b in zip(*(both[arm][mode] for arm in s.READERS), strict=True):
            assert (
                a["status"] == b["status"]
                and a.get("proof") == b.get("proof")
                and a.get("view") == b.get("view")
            )
    return entries, both, summaries


def freeze(src, *pins):
    start = c.start()
    destination = s.fresh("freeze")
    parts = [(arm, mode) for arm in s.READERS for mode in s.METHODS]
    manifest = {name(a, b): v for (a, b), v in zip(parts, pins, strict=True)}
    entries, _, report = read(src, manifest, replay=True)
    binds = {
        str(E / "sources.json"): src,
        **c.pins([R / "seal.py"]),
        **{str(E / (m.pack(a, b) + ".json")): manifest[name(a, b)] for a, b in parts},
    }
    c.verify(binds)
    print(
        c.save(
            destination,
            dict(
                bindings=binds,
                manifest=manifest,
                src=src,
                n=len(entries),
                verification=report,
                cost=c.cost(start),
            ),
        )
    )


def sealed(pin):
    data = s.verified("freeze", pin)
    entries, both, report = read(data["src"], data["manifest"], replay=False)
    assert len(entries) == data["n"] and report == data["verification"]
    return data, entries, both


if __name__ == "__main__":
    freeze(*sys.argv[1:])
