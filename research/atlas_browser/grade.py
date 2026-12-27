"""Compare the real WebAssembly responses to native pixels, with changed cases retained."""

import sys
from statistics import median
import numpy as np
from equisymbol.visual_dialogue import ink, reading
from . import study as a
from .study import c, s


def decision(r):
    return (r["title"], r["status"], r["cells"])


def main(issued, pin):
    t, b = a.begin(
        "result",
        a.R / "grade.py",
        a.path("issued"),
        s.path("audit"),
        s.path("result"),
        s.S / "reading.py",
        s.A / "outcomes.jsonl.gz",
    )
    web = a.read("issued", issued)
    release = a.read("build", web["build"])
    result, seal, d = a.roots(pin)
    assert web["reservation"] == seal["reservation"] and release["fit"] == seal["fit"]
    actual = list(c.consume(a.W / a.DRAFT, web["ledger"]))
    byid = {r["id"]: r for r in actual}
    n = len(d["people"])
    assert len(byid) == len(actual) == 22 * n == web["questions"]
    rows = []
    methods = ("standard", "serif", "erased", "typed")
    versions = {v: [] for v in methods}
    native = {
        r["key"]: r
        for r in c.consume(
            s.W / "compact/checked.jsonl.gz", seal["arms"]["compact"]["ledger"]
        )
    }
    records = list(c.consume(s.A / "outcomes.jsonl.gz", result["ledger"]))
    assert len(native) == len(records) == n * 16
    details = {}
    for i, row in enumerate(records):
        j = row["index"]
        tag = f"{j}-{row['side']}"
        assert actual[i]["id"] == tag
        y = native[tag]
        q = d["cases"][j]
        assert q["index"] == j and row["source"] == q["files"][row["side"]]
        raw = c.check(s.BANK / (tag + ".png"), row["source"]).read_bytes()
        image = ink.photo(raw)
        source = c.digest(image.convert("L").tobytes())
        strip = s.m.unroll(image)
        pixel = c.digest(strip.ink.tobytes())
        d0 = byid[tag]
        for r in [d0, byid[f"{j}-typed"]] if row["side"] == "standard" else [d0]:
            side = r["id"].split("-")[-1]
            assert source == r["source"]
            cells = []
            if r["packet"]:
                payload = c.check(
                    a.W / "packets" / (r["id"] + ".eqg"), r["packet"]
                ).read_bytes()
                cells = [g.digest for g in reading.opaque(payload).cells]
            assert cells == r["cells"] and bool(cells) == (r["status"] == "complete")
            ref = y["focus"]
            match = (r["title"], r["status"], cells) == (
                ref["title"],
                y["status"],
                y["cells"],
            )
            expected = row["expected"]
            title = r["title"] == row["head"]
            order = r["order"]["captions"] == [d["keys"][f] for f in q["fields"]]
            good = title and (
                order and r["status"] == "unavailable"
                if row["direction"] == "absent"
                else cells == expected
            )
            original = row["predictions"]["original"]["hit"]
            equal_caption = r["order"]["captions"] == ref["order"]["captions"]
            frame = [i["frame"] for i in r["points"]] == [
                i["frame"] for i in ref["points"]
            ]
            data = dict(
                input=r["id"],
                lang=row["lang"],
                head=row["head"],
                kind=row["direction"],
                family=row["family"],
                title=r["title"],
                status=r["status"],
                captions=r["captions"],
                cells=cells,
                packet=r["packet"],
                native=tag,
                ms=r["ms"],
                hit=good,
                opened=title,
                issued=bool(cells),
                original=original,
                match=match,
                same_strip=pixel == r["strip"],
                same_caption=equal_caption,
                same_frames=frame,
                mass_error=abs(r["order"]["mass"] - ref["order"]["mass"]),
                typed_ok=decision(d0) == decision(r),
                fallback=r["fallback"],
            )
            if not match:
                details[r["id"]] = dict(
                    original={k: y[k] for k in ("status", "cells", "head", "focus")},
                    browser={
                        k: r[k]
                        for k in (
                            "status",
                            "cells",
                            "title",
                            "points",
                            "order",
                            "lower",
                        )
                    },
                )
            versions[side].append(data)
            rows.append(data)
    assert len(rows) == len(actual)
    metrics = {}
    checks = {}
    for mode, z in versions.items():
        ns = len(z)
        stats = {
            k: sum(int(r[k]) for r in z)
            for k in (
                "match",
                "typed_ok",
                "fallback",
                "same_caption",
                "same_strip",
                "same_frames",
                "issued",
            )
        }
        metrics[mode] = dict(
            n=ns,
            **stats,
            median_ms=median(x["ms"] for x in z),
            total_s=sum(x["ms"] for x in z) / 1000,
            max_mass_error=max(r["mass_error"] for r in z),
        )
        checks[mode + "_parity"] = 100 * stats["match"] >= 99 * ns
    checks["typed_standard"] = metrics["typed"]["typed_ok"] == len(d["cases"])
    photos = [r for k in methods[:3] for r in versions[k]]
    matches = sum(x["match"] for x in photos)
    checks["overall"] = matches * 100 >= len(photos) * 99
    checks["native_admission"] = result["passed"]
    ix = np.random.default_rng(s.SEED).integers(n, size=(10000, n))
    outcomes = {}
    for lang in ("zh", "en"):
        outcomes[lang] = {}
        for mode in ("standard", "serif", "typed"):
            pos = [
                r for r in versions[mode] if r["lang"] == lang and r["kind"] != "absent"
            ]
            neg = [
                r for r in versions[mode] if r["lang"] == lang and r["kind"] == "absent"
            ]
            assert [(r["family"], r["kind"]) for r in pos] == [
                (i, direction) for i in range(n) for direction in ("first", "second")
            ]
            bars = [
                np.all(np.array([r[k] for r in pos]).reshape(n, 2), axis=1).astype(int)
                for k in ("hit", "original")
            ]
            lo, hi = np.quantile((bars[0] - bars[1])[ix].mean(1), [0.025, 0.975])
            a0 = sum(x["issued"] for x in neg)
            both = int(bars[0].sum())
            outcomes[lang][mode] = dict(
                complete=sum(r["hit"] for r in pos),
                title=sum(r["opened"] for r in pos),
                both=both,
                original_both=int(bars[1].sum()),
                interval=[float(lo), float(hi)],
                unavailable=sum(x["hit"] for x in neg),
                false_return=a0,
            )
            checks[f"{lang}_{mode}"] = both * 4 >= n * 3 and a0 * 20 <= n
            if mode == "standard":
                checks[lang + "_gain"] = bool(lo > 0)
    ledger = c.rows(a.A / "outcomes.jsonl.gz", rows)
    changes = c.save(a.A / "differences.json", details)
    a.finish(
        "result",
        t,
        b,
        issued=issued,
        audit=pin,
        decision_fields=["title", "status", "cells"],
        ledger=ledger,
        differences=changes,
        checks=checks,
        passed=all(checks.values()),
        photos=len(photos),
        matched=matches,
        families=n,
        measures=metrics,
        timings=dict(
            median_ms=median(r["ms"] for r in photos[1:]),
            all_s=sum(r["ms"] for r in photos) / 1e3,
            first_ms=photos[0]["ms"],
            reader_open_ms=web["startup"]["elapsed"],
        ),
        per_language=outcomes,
        verified_packets=sum(r["issued"] for r in rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
