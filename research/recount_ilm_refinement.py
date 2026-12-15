"""Direct event, category, grouping and percentile checks of the paired result."""

from collections import Counter, defaultdict
import sys
from time import perf_counter
import numpy as np

from research import score_ilm_refinement as scored
from research import read_ilm_refinement as optical, emit_ilm_refinement as emit
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt

CHECK = emit.BASE / "recount.json"
VERSIONS = ("original", "continued", "single", "full", "rank4")
METRICS = (
    "strict",
    "initial",
    "main",
    "literal",
    "pictures",
    "entry",
    "tone",
    "name",
    "ended",
    "grounded",
    "full_statement",
    "construction",
    "valid",
)


def recount(replies, grade, label, page, earlier, visit):
    article, _, origin = label
    head = article["head"]
    ix = article["order"][::-1] if grade["reverse"] else article["order"]
    photos = article["images"]
    rotation = int(grade["layout"] == "substitute")
    pictures = [photos[(int(i) + rotation) % len(photos)] for i in ix]
    for arm in VERSIONS:
        for optical_record in ("reader", "unique"):
            key = arm if optical_record == "reader" else arm + "_unique"
            q = replies["outputs"][arm][optical_record]
            assert q["hash"] == grade["hash"][arm] and q["stop"] == grade["stop"][arm]
            surface = q["raw"]
            visible = q["images"]
            expected = grade["grades"][key]
            ended = q["stop"] == "eos"
            valid = q["valid"]
            name = valid and head in surface
            tone = valid and not set(earlier.fields(surface)).isdisjoint(
                earlier.fields(article["pronunciation"])
            )
            correct_picture = visible == pictures and not earlier.INVALID.search(surface)
            entry = visit is None or (
                visit["status"] == "found" and visit["record"] == article["record"]
            )
            literal = name and tone and correct_picture and ended and valid
            main = entry and literal
            claims = earlier.citations(page, surface) if valid else []
            flags = dict(
                main=main,
                strict=main and surface.startswith(head),
                initial=valid and surface.startswith(head),
                literal=literal,
                pictures=correct_picture,
                entry=entry,
                tone=tone,
                name=name,
                ended=ended,
                grounded=main and len(claims) > 0,
                full_statement=main and (origin.field, origin.section) in claims,
                construction=main and any(field != "hint" for field, _ in claims),
                valid=valid,
            )
            assert all(flags[k] == expected[k] for k in METRICS)
        a = replies["outputs"][arm]["reader"]
        location = a["raw"].find(head)
        assert grade["appearance"][arm] == (
            "missing" if location < 0 else "drawn" if location in dict(a["confidence"]) else "lifted"
        )
    return 10


def subset(rows, official):
    assert len(rows) == official["n"]
    if not rows:
        return
    assert len({r["family"] for r in rows}) == official["families"]
    for arm, values in official["totals"].items():
        count = Counter()
        units = defaultdict(list)
        starts = defaultdict(list)
        for r in rows:
            flags = r["grades"][arm]
            count.update([k for k, v in flags.items() if v])
            units[r["family"]].append(flags["main"])
            starts[r["family"]].append(flags["strict"])
            if arm in VERSIONS:
                count["head_" + r["appearance"][arm]] += 1
                count["stop_" + r["stop"][arm]] += 1
        count["all_correct"] = sum(all(v) for v in units.values())
        count["strict_all"] = sum(all(v) for v in starts.values())
        count["any_correct"] = sum(any(v) for v in units.values())
        assert all(count[k] == n for k, n in values.items())
        assert not set(count) - set(values)


def population(rows, report):
    subset(rows, report)
    for col, field, val in (
        ("en", "language", "en"),
        ("zh", "language", "zh"),
        ("both_new", "new", 2),
        ("family_seen", "exposure", True),
        ("other_family", "exposure", False),
    ):
        subset([r for r in rows if r[field] == val], report[col])
    n = report["families"]
    trial = np.random.Generator(np.random.PCG64(8125236)).integers(n, size=(10000, n))
    assert len(rows) == 4 * n and [r["uid"] for r in rows] == list(range(4 * n))
    for key, stats in report["paired"].items():
        method, field, baseline = key.split("_")
        z = np.array([int(r["grades"][method][field]) - int(r["grades"][baseline][field]) for r in rows])
        assert (
            stats["positive"] == sum(z > 0)
            and stats["negative"] == sum(z < 0)
            and stats["zero"] == sum(z == 0)
        )
        assert stats["delta"] == z.mean()
        for tag, sign in (("first_gain", 1), ("first_loss", -1)):
            assert stats[tag] == next(
                (r["uid"] for r, y in zip(rows, z, strict=True) if y == sign), None
            )
        simulated = z.reshape(n, 4).sum(1)[trial].sum(1) / (4 * n)
        assert stats["interval"] == np.percentile(simulated, [2.5, 97.5]).tolist()
    return len(report["paired"])


def review(metrics, decision):
    ready = {}
    for arm in ("full", "rank4"):
        votes = []

        def vote(key, value):
            assert decision[arm][key] == value
            votes.append(bool(value))

        for k in ("dev", "test"):
            for layout in ("intact", "substitute"):
                votes0 = metrics[k + "_" + layout]["paired"][arm + "_pictures_original"]
                vote(k + "_" + layout + "_pictures", votes0["interval"][0] > -0.03)
            a = metrics[k + "_intact"]
            for field in ("strict", "main"):
                for rival in ("original", "continued"):
                    prefix = arm + "_" + field + "_" + rival
                    vote(k + "_" + prefix, min(a["paired"][prefix]["interval"]) > 0)
                    for lang in ("en", "zh"):
                        y = a[lang]["totals"]
                        vote(k + "_" + lang + "_" + prefix, y[arm][field] > y[rival][field])
            if arm == "rank4":
                vote(k + "_strict_vs_full", min(a["paired"]["rank4_strict_full"]["interval"]) > -0.01)
        vote("retained", metrics["previous_selected"]["paired"][arm + "_main_original"]["delta"] >= 0)
        assert len(decision[arm]) == len(votes)
        ready[arm] = all(votes)
    return "rank4" if all(ready.values()) else "full" if ready["full"] else "original"


def verify_structure(wire, summary):
    w = wire["replies"]
    draft = wire.get("computed", w["original"])
    if not draft:
        assert all(q is None for q in w.values())
        summary["capacity"] += 1
        return
    summary["drafts"] += 1
    for k in ("full", "rank4"):
        s = w[k]
        assert s["page"] == draft["page"] and s["stop"] == draft["stop"]
        summary[k + "_end"] += 1
        for a, b in zip(draft["trace"], s["trace"], strict=True):
            assert a["offset"] == b["offset"] and a["width"] == b["width"]
            if a["verb"] == 0:
                assert b["verb"] in (0, 1) and b["logp"] <= a["logp"]
                if b["verb"] == 1:
                    assert b["begin"] == b["end"] and b["width"] == 1
                    summary[k + "_refined"] += 1
                else:
                    summary[k + "_unchanged_draw"] += 1
            else:
                assert a == b
                summary[k + ("_original_lift" if a["verb"] == 1 else "_control")] += 1


def main(pin):
    t = perf_counter()
    root = cpu()
    if CHECK.exists() or not __debug__ or sha(scored.NOTE) != pin:
        raise ValueError("Sign primary totals first")
    primary = read(scored.NOTE)
    assert all(sha(k) == v for k, v in primary["code"].items())
    ledger = optical.verified(primary["interpretation"])
    raw = emit.authenticated(ledger["bind"]["raw"])
    sample = {(k[0]["split"], k[0]["ordinal"]): k for k in scored.labels()}
    pre = scored.earlier_test
    sample.update({("old_" + k[0]["split"], k[0]["ordinal"]): k for k in pre.labels()})
    assert len(sample) == 768
    prior = scored.art.former.sources()
    previous = pre.data.previous
    visits = list(load_rows(previous.ROWS, read(previous.NOTE)["visits"]))
    cases = defaultdict(list)
    verified = defaultdict(Counter)
    grades = intervals = 0
    for r, v, w in zip(
        load_rows(scored.ROWS, primary["grades"]),
        load_rows(optical.ROWS, ledger["readings"]),
        emit.ledger(raw),
        strict=True,
    ):
        part, index, layout = v["split"], v["uid"], v["layout"]
        assert (w["split"], w["uid"], w["layout"]) == (part, index, layout)
        assert tuple(r[k] for k in ("split", "uid", "layout", "family", "language", "reverse")) == (
            part,
            index,
            layout,
            index // 4,
            ("en", "zh")[(index // 2) % 2],
            index % 2,
        )
        tag = part + "_" + layout
        if part == "previous":
            label = prior[index // 4]
            visit = visits[index]["visit"]
        else:
            label = sample[part, index // 4]
            visit = None
            assert (r["exposure"], r["new"]) == (label[0]["fit"], label[0]["new"])
        verify_structure(w, verified[tag])
        grades += recount(v, r, label, label[1], scored.art.former.earlier, visit)
        cases[tag].append(r)
    assert grades == 71680 and set(cases) == set(primary["metrics"])
    for name, rows in cases.items():
        intervals += population(rows, primary["metrics"][name])
    policy = review(primary["metrics"], primary["checks"])
    assert policy == primary["policy"] and intervals == 441
    rotation = {}
    for section in ("dev", "test", "old_dev", "old_test"):
        stats = {}
        for k in VERSIONS:
            t0 = Counter()
            for a, b in zip(cases[section + "_intact"], cases[section + "_substitute"], strict=True):
                assert a["uid"] == b["uid"]
                t0["unchanged"] += int(a["hash"][k] == b["hash"][k])
                for field in ("strict", "pictures", "main", "initial"):
                    t0[field] += int(a["grades"][k][field] and b["grades"][k][field])
            stats[k] = t0
        rotation[section] = stats
    cost = receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 2700
    write(
        CHECK,
        dict(
            result=pin,
            code=sha(__file__),
            structure=verified,
            grades=grades,
            intervals=intervals,
            policy=policy,
            rotation=rotation,
            cost=cost,
        ),
    )
    print(sha(CHECK), policy, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
