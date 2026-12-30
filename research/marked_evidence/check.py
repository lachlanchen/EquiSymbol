"""Read all emitted strings and projected sites back. Recompute scores and intervals."""

from collections import Counter, defaultdict
from math import sqrt
import sys
import numpy as np

from research.turn_memory import check as independent, census
from . import study as s, project, seal, grade
from .study import c, previous


def check(a, b):
    assert abs(a - b) < 2e-11, (a, b)
    return float(abs(a - b))


def recount(pin):
    doc = s.read("result", pin)
    assert doc["seed"] == 30270104 and doc["registration"] == s.PLAN
    table, (mark, runs) = grade.open_all(doc["project"])
    assert table["seal"] == doc["seal"]
    sealed = previous.read("result", doc["prior"])
    assert sealed["seal"] == mark["baseline"] and mark["verified"]
    seen = iter(s.rows(doc, grade.FILE))
    addresses = iter(s.rows(table, project.PAGES))
    raw = c.read(census.DEV, census.d.DEV)["data"]
    domains = defaultdict(list)
    for x, d in enumerate(raw):
        domains[d["source"]].append(x)
    assert len(domains) == 5 and len(raw) == 500
    idx = []
    index = Counter()
    records = {}
    worst = 0.0
    for arm in ("words", "flat", "root"):
        for mode in ("clean", "typed", "substitute"):
            measurable = mode != "substitute"
            captured = iter(seal.rows(arm, runs[arm], mode))
            totals = defaultdict(lambda: np.zeros((500, 2)))
            eligible = 0
            for x, p in enumerate(raw):
                m = len(p["questions"])
                coords = [next(addresses) for _ in range(m)] if measurable else []
                answers = [p["answers"], *p["additional_answers"].values()]
                for j in range(m):
                    orig = next(captured)
                    r = next(seen)
                    assert (
                        r["index"],
                        r["turn"],
                        r["arm"],
                        r["mode"],
                        r["domain"],
                    ) == (x, j, arm, mode, p["source"])
                    assert (x, j, r["ink"], r["display"]) == (
                        orig["index"],
                        orig["turn"],
                        orig.get("original"),
                        orig.get("display"),
                    )
                    assert all(a[j]["turn_id"] == j + 1 for a in answers)
                    gold = [a[j]["input_text"] for a in answers]
                    text = orig.get("text") or ""
                    valid = orig["failure"] is None and bool(text.strip())
                    assert r["valid"] == valid
                    em, f1 = independent.scores(gold, text)
                    worst = max(worst, check(r["raw_em"], em), check(r["raw_f1"], f1))
                    f1 = f1 if valid else 0.0
                    em = em if valid else 0.0
                    computed = dict(f1=f1, em=em, joint_all=0.0)
                    if measurable:
                        site = coords[j]
                        assert (
                            site["arm"],
                            site["mode"],
                            site["index"],
                            site["turn"],
                            site["glyphs"],
                        ) == (arm, mode, x, j, r["interval"])
                        g = p["answers"][j]
                        a, b = g["span_start"], g["span_end"]
                        active = 0 <= a < b <= len(p["story"]) and census.ink(
                            g["span_text"]
                        ) == census.ink(p["story"][a:b])
                        assert (r["cosine"] is not None) == active
                        if active:
                            ref = set(range(a, b))

                            def overlap(seq):
                                return (
                                    len(set(seq) & ref)
                                    / (sqrt(len(seq)) * sqrt(len(ref)))
                                    if seq
                                    else 0.0
                                )

                            sel = site["interval"]
                            co = overlap(sel)
                            iou = len(ref & set(sel)) / len(ref | set(sel))
                            computed.update(
                                joint_all=f1 * co,
                                joint=f1 * co,
                                cosine=co,
                                iou=iou,
                                half=int(iou >= 0.5),
                                quote_cosine=overlap(site["quotation"]),
                                rotated=overlap(coords[(j + 1) % m]["interval"]),
                                answer_exact_location=int(em == 1.0 and iou >= 0.5),
                                selected=len(sel),
                                supplied=len(ref),
                                overlap=len(ref & set(sel)),
                            )
                            eligible += 1
                    for k, v in computed.items():
                        worst = max(worst, check(r[k], v))
                        totals[k][x] += [v, 1.0]
                    index[arm, mode] += 1
                    if (arm, mode) == ("words", "clean"):
                        idx.append(x)
            assert next(captured, None) is None
            report = doc["results"][arm][mode]["all"]
            assert (
                report["eligible"] == eligible
                and 7983 == index[arm, mode] == report["n"]
            )
            for k, values in totals.items():
                z, n = values.sum(0)
                worst = max(worst, check(z / n, report[k]))
            records[arm, mode] = totals
            print(arm, mode, eligible, worst, flush=True)
    assert next(seen, None) is None and next(addresses, None) is None
    assert len(idx) == 7983 and doc["rows"] == 9 * 7983
    return doc, domains, records, worst


def intervals(doc, domains, records):
    rng = np.random.default_rng(30270104)
    draws = np.hstack(
        [
            rng.choice(domains[k], size=(10000, 100))
            for k in ("mctest", "gutenberg", "race", "cnn", "wikipedia")
        ]
    )
    worst = count = 0
    for mode, contrasts in doc["comparisons"].items():
        for title, block in contrasts.items():
            u, v = title.split("-")
            for metric, item in block.items():
                base = records[u, mode][metric]
                if v in {"rotated", "quotation"}:
                    ctrl = records[u, mode][
                        "quote_cosine" if v == "quotation" else "rotated"
                    ]
                elif v == "substitute":
                    ctrl = records[u, "substitute"][metric]
                else:
                    ctrl = records[v, mode][metric]
                assert np.array_equal(ctrl[:, 1], base[:, 1])
                diff = base[:, 0] - ctrl[:, 0]
                den = base[:, 1]
                y = diff[draws].sum(1) / den[draws].sum(1)
                lo, hi = np.percentile(y, (2.5, 97.5))
                assert int(den.sum()) == item["n"]
                worst = max(
                    worst,
                    check(diff.sum() / den.sum(), item["change"]),
                    check(item["ci"][0], lo),
                    check(item["ci"][1], hi),
                )
                count += 1
    assert count == 69
    return count, worst


def main(pin):
    t, b = s.begin(
        "check",
        s.path("result"),
        s.R / "grade.py",
        s.R / "check.py",
        previous.R / "check.py",
    )
    assert __debug__
    doc, domains, records, delta = recount(pin)
    n, error = intervals(doc, domains, records)
    size = sum(f.stat().st_size for f in s.W.rglob("*") if f.is_file())
    assert size < 23 << 30
    s.finish(
        "check",
        t,
        b,
        result=pin,
        project=doc["project"],
        seal=doc["seal"],
        intervals=n,
        max_delta=delta,
        interval_delta=error,
        rows=doc["rows"],
        byte_count=size,
        originals=2 * 3 * 7983,
        decision=doc["decision"],
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
