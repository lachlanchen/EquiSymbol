"""Rebuild per-view truth directly from original art, logits, replies and pixels."""

from collections import defaultdict
from functools import lru_cache
import sys
import numpy as np
import cv2
import torch
from radial.stream_folio import Glyph
from equisymbol import quote_visually
from equisymbol.visual_dialogue import ink, reading
from research.point_and_read.audit import replay
from . import study as s
from .study import c, p


def verify_rates(events, total, seed, fresh):
    ng = total["groups"]
    n = total["subjects"]
    assert len(events) == 8 * n
    assert sorted({f for f, v, d in events}) == list(range(n))
    samples = np.random.default_rng(seed).integers(0, ng, (10000, ng))
    scores = defaultdict(dict)
    tested = 0
    for arm, q in total["arms"].items():

        def obs(f, v, d):
            return events[(f, v, d)][arm]

        both = {}
        for v in ("standard", "serif"):
            expected = q["views"][v]
            items = [obs(f, v, d) for f in range(n) for d in ("first", "second")]
            missing = [obs(f, v, "absent") for f in range(n)]
            assert sum(a[0] for a in items) == expected["hits"]
            assert sum(a[1] for a in items) == expected["issued"]
            assert sum(a[0] for a in missing) == expected["absent_correct"]
            assert sum(a[1] for a in missing) == expected["absent_issued"]
            passed = [
                obs(f, v, "first")[0] and obs(f, v, "second")[0] for f in range(n)
            ]
            assert sum(passed) == expected["both"]
            both[v] = passed
        both["both_prints"] = [all(x) for x in zip(*both.values(), strict=True)]
        assert sum(both["both_prints"]) == q["all_four"]
        for v, h in both.items():
            scores[arm][v] = np.asarray(h, dtype=int)
            if fresh:
                count = sum(u and v2 for u, v2 in zip(h[::2], h[1::2], strict=True))
                assert count == (
                    q["groups_four"] if v == "both_prints" else q["groups_both"][v]
                )
        stride = 2 if fresh else 1
        erased = [
            obs(f, "erased", d)
            for f in range(0, n, stride)
            for d in ("first", "second")
        ]
        scores[arm]["safe"] = np.array([1 - int(a[1]) for a in erased])
        assert sum(a[1] for a in erased) == q["erased"]["issued"]
        assert sum(a[2] for a in erased) == q["erased"]["certified"]
        assert len(erased) == q["erased"]["n"]
    for comparison, z in total["comparisons"].items():
        assert fresh
        for key, r in z.items():
            v = scores["absence"][key] - scores[comparison][key]
            assert sum(v > 0) == r["gains"] and sum(v < 0) == r["losses"]
            assert abs(float(sum(v)) / n - r["delta"]) < 1e-14
            dist = (
                np.concatenate((v[2 * samples], v[2 * samples + 1]), axis=1).sum(axis=1)
                / n
            )
            np.testing.assert_allclose(
                np.percentile(dist, [2.5, 97.5]), r["interval"], rtol=0, atol=1e-14
            )
            tested += 1
    return tested


def main(pin):
    result = s.read("result", pin)
    sealed = s.read("sealed", result["sealed"])
    roots = {"previous": p.M, "control": s.M / "control", "absence": s.M / "absence"}
    t, b = s.begin(
        "recount",
        s.R / "recount.py",
        p.R / "audit.py",
        p.prior.R / "audit.py",
        s.path("result"),
        s.path("sealed"),
        s.A / "outcomes.jsonl.gz",
        "equisymbol/quote_visually.py",
        p.S / "reading.py",
        *(
            path / name
            for path in roots.values()
            for name in ("reader.json", "reader.safetensors")
        ),
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    reader = {}
    raw = {}
    for arm, digest in sealed["pins"].items():
        d = s.read("write-" + arm, digest)
        fit = (
            s.read(arm, d[arm])
            if arm != "previous"
            else c.read(p.path("fit"), d["bindings"][str(p.path("fit"))])
        )
        reader[arm] = p.m.Reader.load(roots[arm], pin=fit["package"])
        raw[arm] = {
            r["key"]: r for r in c.consume(s.W / arm / "answers.jsonl.gz", d["ledger"])
        }
        assert len(raw[arm]) == d["all_calls"]
    plans = {
        "fresh": (s.read("reservation", sealed["reservation"]), s.B),
        "diagnostic": (p.read("reservation", s.PREVIOUS), p.BANK),
    }
    book = p.atlas.Atlas()
    alpha = quote_visually.names_for(book.entries)

    @lru_cache(maxsize=None)
    def art(title):
        if title not in book.entries:
            return {}
        return {
            g["stage"]: Glyph.from_image(ink.photo(book.picture(g))).digest
            for g in book.entries[title].pictures
        }

    records = defaultdict(dict)
    gaps = []
    payloads = 0
    for row in c.consume(s.A / "outcomes.jsonl.gz", result["ledger"]):
        split = row["split"]
        plan, bank = plans[split]
        i = row["index"]
        view = row["view"]
        case = plan["cases"][i]
        family = case["family"]
        u = (
            plan["groups"][family // 2]["members"][family % 2]
            if split == "fresh"
            else plan["people"][family]
        )
        title = u["head"]
        want = case["fields"]
        target = [art(title).get(f) for f in want]
        assert (want, title, target) == (row["fields"], row["head"], row["expected"])
        assert row["source"] == case["files"][view]
        image = ink.photo(c.check(bank / f"{i}-{view}.png", row["source"]).read_bytes())
        key = f"{split}-{i}-{view}"
        events = records[(split, case["lang"])]
        unique = (family, view, case["order"])
        assert unique not in events
        events[unique] = {}
        for arm, a in row["arms"].items():
            d = raw[arm].pop(key)
            folder = s.W / arm / key
            assert row["source"] == d["source"] and a["receipt"] == d["receipt"]
            r = c.read(folder / "reply.json", d["receipt"])
            f = r["focus"]
            gaps.append(replay(reader[arm], alpha, image, f))
            j = f["points"][0]
            certain = j["frame"] == 255 and j["weight"] > 0.5 and j["location"] is None
            assert certain == a["margin_majority"] and (
                not certain or f["title"] is None
            )
            assert (r.get("sheet") or {}).get("title") == a["head"]
            names = {v: k for k, v in plan["keys"].items()}
            fields = [names[x] for x in f["order"]["captions"]]
            cells = []
            assert a["eqg"] == r["files"].get("answer.eqg")
            if a["eqg"]:
                packet = reading.opaque(
                    c.check(folder / "answer.eqg", a["eqg"]).read_bytes()
                )
                cells = [g.digest for g in packet.cells]
                payloads += len(cells)
            pool = art(f["title"])
            issued = bool(
                pool
                and f["order"]["confident"]
                and fields
                and len(fields) == len(set(fields)) <= 3
                and all(k in pool for k in fields)
            )
            assert issued == a["issued"] == bool(cells)
            assert a["cells"] == cells == ([pool[k] for k in fields] if issued else [])
            assert r["stop"] == a["stop"] == ("complete" if cells else "abstain")
            good = f["title"] == title and want == fields and f["order"]["confident"]
            if None in target:
                good = bool(good and not issued and r["status"] == "unavailable")
            else:
                good = bool(good and view != "erased" and cells == target and issued)
            assert a["hit"] == good and a["ordered"] == (fields == want)
            events[unique][arm] = (good, issued, certain)
        if len(gaps) % 384 == 0:
            print(key, len(gaps), flush=True)
    assert not any(raw.values()) and len(gaps) == result["answers"]
    assert sum(map(len, records.values())) == result["views"]
    comparisons = sum(
        verify_rates(rows, result["performance"][split][lang], s.SEED, split == "fresh")
        for (split, lang), rows in records.items()
    )
    assert comparisons == 16
    s.publish(
        "recount",
        t,
        b,
        result=pin,
        calls=len(gaps),
        cells=payloads,
        intervals=comparisons,
        largest_error=max(i for i, j in gaps),
        minimum_gap=min(j for i, j in gaps),
        recovered=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
