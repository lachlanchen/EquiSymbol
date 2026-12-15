"""Direct event, category, grouping and percentile checks of the paired result."""

from collections import Counter, defaultdict
import sys
from time import perf_counter
import numpy as np

from research import score_ilm_singles as scored
from research import read_ilm_singles as optical, issue_ilm_singles as emit
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt

CHECK = emit.BASE / "recount.json"
VERSIONS = ("original", "continued", "single")
METRICS = (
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
    return 6


def subset(rows, official):
    assert len(rows) == official["n"]
    if not rows:
        return
    assert len({r["family"] for r in rows}) == official["families"]
    for arm, values in official["totals"].items():
        count = Counter()
        units = defaultdict(list)
        for r in rows:
            flags = r["grades"][arm]
            count.update([k for k, v in flags.items() if v])
            units[r["family"]].append(flags["main"])
            if arm in VERSIONS:
                count["head_" + r["appearance"][arm]] += 1
                count["stop_" + r["stop"][arm]] += 1
        count["all_correct"] = sum(all(v) for v in units.values())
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
    trial = np.random.Generator(np.random.PCG64(8125235)).integers(n, size=(10000, n))
    assert len(rows) == 4 * n and [r["uid"] for r in rows] == list(range(4 * n))
    for key, stats in report["paired"].items():
        field, baseline = key.rsplit("_", 1)
        z = np.array(
            [int(r["grades"]["single"][field]) - int(r["grades"][baseline][field]) for r in rows]
        )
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


def main(pin):
    t = perf_counter()
    root = cpu()
    if CHECK.exists() or not __debug__ or sha(scored.NOTE) != pin:
        raise ValueError("Need the signed primary report")
    primary = read(scored.NOTE)
    assert all(sha(k) == v for k, v in primary["code"].items())
    ledger = optical.verified(primary["interpretation"])
    signed = list(load_rows(scored.ROWS, primary["grades"]))
    sample = {(k[0]["split"], k[0]["ordinal"]): k for k in scored.labels()}
    previous = scored.art.former.sources()
    visits = list(load_rows(emit.data.previous.ROWS, read(emit.data.previous.NOTE)["visits"]))
    grades = intervals = 0
    cases = defaultdict(list)
    for r, v in zip(signed, load_rows(optical.ROWS, ledger["readings"]), strict=True):
        split, index, layout = v["split"], v["uid"], v["layout"]
        assert tuple(r[k] for k in ("split", "uid", "layout", "family", "language", "reverse")) == (
            split,
            index,
            layout,
            index // 4,
            ("en", "zh")[(index // 2) % 2],
            index % 2,
        )
        if split == "previous":
            label = previous[index // 4]
            visit = visits[index]["visit"]
        else:
            label = sample[split, index // 4]
            visit = None
            assert (r["exposure"], r["new"]) == (label[0]["fit"], label[0]["new"])
        grades += recount(v, r, label, label[1], scored.art.former.earlier, visit)
        cases[split, layout].append(r)
    assert len(signed) == 3072 and len(cases) == 5 and grades == 18432
    metrics = primary["metrics"]
    decision = {}
    for (part, layout), rows in cases.items():
        stats = metrics[part] if part == "previous" else metrics[part][layout]
        intervals += population(rows, stats)
        if part == "previous":
            decision["retained"] = (
                stats["totals"]["single"]["main"] >= stats["totals"]["original"]["main"]
            )
            continue
        decision[f"{part}_{layout}_pictures"] = (
            stats["paired"]["pictures_original"]["interval"][0] > -0.03
        )
        if layout == "intact":
            for arm in ("original", "continued"):
                decision[f"{part}_better_{arm}"] = stats["paired"]["main_" + arm]["interval"][0] > 0
                for lang in ("en", "zh"):
                    totals = stats[lang]["totals"]
                    decision[f"{part}_{lang}_better_{arm}"] = (
                        totals["single"]["main"] > totals[arm]["main"]
                    )
    assert decision == primary["checks"] and all(decision.values()) == primary["offer"]
    # Intact and rotated pages have different addresses. Compare the actual
    # reply when the requested illustrations change position.
    contrast = {}
    for split in emit.data.SPLITS:
        summary = {}
        for arm in VERSIONS:
            record = Counter()
            for x, y in zip(cases[split, "intact"], cases[split, "substitute"], strict=True):
                assert x["uid"] == y["uid"]
                a, b = x["grades"][arm], y["grades"][arm]
                record["identical_ink"] += int(x["hash"][arm] == y["hash"][arm])
                record["both_picture_pairs"] += int(a["pictures"] and b["pictures"])
                record["both_complete"] += int(a["main"] and b["main"])
                if a["pictures"] and b["pictures"]:
                    assert x["hash"][arm] != y["hash"][arm]
            summary[arm] = record
        contrast[split] = summary
    cost = receipt(root, t)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    write(
        CHECK,
        dict(
            result=pin,
            code=sha("research/recount_ilm_singles.py"),
            component_fields=list(METRICS),
            grades=grades,
            intervals=intervals,
            decisions=decision,
            rotation=contrast,
            cost=cost,
        ),
    )
    print(sha(CHECK), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
