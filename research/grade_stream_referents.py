"""Predeclared referent tests and whole-pair uncertainty for both languages."""

from __future__ import annotations
from collections import defaultdict
from functools import lru_cache
import sys
import time
import numpy as np

from research import score_stream_referents as scores
from research.emit_stream_deictic import FIRST, NEXT, PUB, METHODS, load_rows
from research.stream_legend import sha, write, read
from research.emit_stream_inline import cpu, receipt

SEED = 841202
REPORT = PUB / "result.json"
ORDER = ("en", "zh")
SOURCE = ("name", "ink")
KEYS = ("title", "entry", "returned")
EXTENDED = (
    *KEYS,
    "ended",
    "valid",
    "name",
    "tone",
    "language",
    "two",
    "pictures",
    "reversed",
    "invalid_mark",
    "main",
    "cited",
    "grounded",
    "construction",
)


@lru_cache(maxsize=4)
def draws(n):
    return np.random.Generator(np.random.PCG64(SEED)).integers(n, size=(10000, n))


def summarize(data, clusters, compare=True):
    n = len(clusters)
    assert n and all(len(y) == n for y in data.values())
    index = {}
    for unit in clusters:
        index.setdefault(unit, len(index))
    positions = np.array([index[u] for u in clusters])
    m = len(index)
    x = {k: np.array(v, dtype=float) for k, v in data.items()}
    results = dict(
        questions=n,
        clusters=m,
        total={k: float(v.sum()) for k, v in x.items()},
        rate={k: float(v.mean()) for k, v in x.items()},
    )
    if not compare:
        return results
    out = {}
    if m > 1:
        sample = draws(m)
        if m == n:
            lengths = n
        else:
            lengths = np.bincount(positions, minlength=m)[sample].sum(1)
    for k, v in x.items():
        if k == "paired":
            continue
        d = x["paired"] - v
        if m == 1 or float(d.min()) == float(d.max()):
            low = high = float(d.mean())
        else:
            sums = np.bincount(positions, weights=d, minlength=m)
            values = sums[sample].sum(1) / lengths
            low, high = np.quantile(values, [0.025, 0.975]).tolist()
        out[k] = dict(
            gain=int((d > 0).sum()), loss=int((d < 0).sum()), delta=float(d.mean()), interval=[low, high]
        )
    return dict(results, paired_minus=out)


def individual(rows, fields, confident=()):
    ms = {}
    for field in fields:
        data = {k: [v["rows"][k][field] for v in rows] for k, x in rows[0]["rows"].items() if field in x}
        ms[field] = summarize(data, [v["cluster"] for v in rows], field in confident)
    return ms


def join(rows, key, expected, metrics):
    sets = defaultdict(list)
    for v in rows:
        sets[key(v)].append(v)
    out = []
    for group, x in sets.items():
        assert len(x) == expected and len({v["cluster"] for v in x}) == 1
        data = {
            k: {m: all(z["rows"][k][m] for z in x) for m in metrics if m in values}
            for k, values in x[0]["rows"].items()
        }
        out.append(dict(cluster=x[0]["cluster"], id=group, rows=data))
    return out


def archive(rows):
    batches = defaultdict(list)
    result = {}
    for x in rows:
        batches[x["item"]["task"]].append(x)
    for name, items in batches.items():
        fields = EXTENDED if name in ("drawing", "direct-zh", "direct-en") else KEYS
        result[name] = individual(items, fields, ("title", "returned", "main", "grounded"))
    for name, parts in (
        ("both_origins", ("word-en", "word-zh")),
        ("competition", ("first", "last")),
        ("both_languages", ("direct-en", "direct-zh")),
    ):
        fields = EXTENDED if name == "both_languages" else KEYS
        matched = join([x for route in parts for x in batches[route]], lambda r: r["id"], 2, fields)
        result[name] = individual(matched, fields, ("title", "main", "grounded"))
    typed = [dict(x, cluster=(x["id"] - 128) // 2) for x in batches["direct-zh"] if x["part"] == "typed"]
    replaced = join(typed + batches["substitute"], lambda x: x["id"], 2, KEYS)
    result["subject_change"] = individual(replaced, KEYS, KEYS)
    return result


def stages(rows):
    result = {}
    for lang in ORDER:
        same = [v for v in rows if v["lang"] == lang and v["item"]["task"] == "stages"]
        assert all(
            len({v["reverse"] for v in same if v["id"] == j}) == 2 for j in {r["id"] for r in same}
        )
        groups = {
            k: [v for v in same if v["reverse"] == i] for i, k in enumerate(("original", "reversed"))
        }
        groups["both"] = join(same, lambda x: x["id"], 2, EXTENDED)
        out = {
            k: individual(
                v, EXTENDED, ("title", "entry", "pictures", "main", "grounded", "construction")
            )
            for k, v in groups.items()
        }
        by = {}
        for key, flt in [
            ("earlier_fit", lambda e: e["part"] == "fit"),
            ("earlier_dev", lambda e: e["part"] == "dev"),
            ("seen_by_writer", lambda e: e["fit"]["group"]),
            ("other", lambda e: not e["fit"]["group"]),
        ]:
            part = [v for v in groups["original"] if flt(v["prior"])]
            if part:
                by[key] = individual(part, ("title", "entry", "main", "grounded", "pictures"))
        out["exposure"] = by
        out["decomposition"] = {
            k: dict(
                no_page=sum(not z["returned"] for z in (x["rows"][k] for x in same)),
                wrong_page=sum(z["returned"] and not z["entry"] for z in (x["rows"][k] for x in same)),
                page_without_main=sum(
                    z["entry"] and not z["main"] for z in (x["rows"][k] for x in same)
                ),
                main_without_page=sum(
                    not z["entry"] and z["main"] for z in (x["rows"][k] for x in same)
                ),
                right_page_main=sum(z["entry"] and z["main"] for z in (x["rows"][k] for x in same)),
            )
            for k in METHODS
        }
        result[lang] = out
    return result


def roles(rows):
    result = {}
    cells = []
    for kind in SOURCE:
        for language in ORDER:
            data = [r for r in rows if r["item"]["task"] == kind and r["lang"] == language]
            checks = defaultdict(set)
            for r in data:
                checks[r["cluster"]].add((r["slot"], r["flip"]))
            assert all(m == {(0, 0), (1, 1), (0, 1), (1, 0)} for m in checks.values())
            fields = (
                ("span", "title", "entry", "returned", "name", "cited", "valid", "ended")
                if kind == "name"
                else ("span", "single", "unread")
            )
            both = ("span", "title", "entry") if kind == "name" else ("span",)
            complete = join(data, lambda x: x["cluster"], 4, both)
            cue = join(data, lambda x: (x["cluster"], x["flip"]), 2, both)
            position = join(data, lambda x: (x["cluster"], x["slot"]), 2, both)
            result[f"{kind}/{language}"] = dict(
                individual=individual(data, fields, both),
                both_cues=individual(cue, both, both),
                both_orders=individual(position, both, both),
                four=individual(complete, both, both),
                by_cue=[individual([v for v in data if v["slot"] == i], both) for i in (0, 1)],
            )
            cells.extend(complete)
    by_pair = defaultdict(list)
    for x in cells:
        by_pair[x["cluster"]].append(x)
    assert all(len(items) == 4 for items in by_pair.values())
    y = {
        k: [sum(int(v["rows"][k]["span"]) for v in vs) / 4 for vs in by_pair.values()]
        for k in METHODS[1:]
    }
    result["average_four"] = summarize(y, list(by_pair))
    result["sixteen"] = summarize(
        {k: [z == 1 for z in values] for k, values in y.items()}, list(by_pair)
    )
    for lang in ORDER:
        data = [v for v in rows if v["item"]["task"] == "replaced" and v["lang"] == lang]
        matched = join(data, lambda r: r["cluster"], 2, ("span",))
        result["replaced/" + lang] = dict(
            individual=individual(data, ("span", "single", "unread"), ("span",)),
            both=individual(matched, ("span",), ("span",)),
        )
    return result


def gate(metrics):
    old = metrics["repeated"]
    lookup = metrics["stages"]
    contrasts = metrics["contrasts"]
    checks = {}
    for lang, bound in (("zh", 0), ("en", -0.03)):
        checks["illustrated/" + lang] = (
            lookup[lang]["original"]["main"]["paired_minus"]["spell"]["interval"][0] > bound
        )
        for role in SOURCE:
            k = role + "/" + lang
            checks[k] = contrasts[k]["four"]["span"]["rate"]["paired"] >= 0.9
    for route in ("listed", "absent", "dureader", "both_origins"):
        q = old[route]["title"]
        p = q["total"]
        checks[route] = max(p["student"], p["spell"]) - p["paired"] <= 0.05 * q["questions"]
    f = old["absent"]["returned"]["total"]
    checks["absent_pages"] = f["paired"] <= f["student"] + 2
    training = contrasts["average_four"]["paired_minus"]["independent"]["interval"][0] > 0
    return dict(criteria=checks, training_effect=training, option=all(checks.values()), default="spell")


def calculate(rows):
    a = [x for x in rows if x["item"]["phase"] == FIRST]
    b = [x for x in rows if x["item"]["phase"] == NEXT]
    assert len(a) == 1650 and len(b) == read(scores.src.RESERVE)["n"]
    return dict(repeated=archive(a), stages=stages(b), contrasts=roles(b))


def main(pin):
    start = time.perf_counter()
    cg = cpu()
    assert __debug__ and not REPORT.exists() and pin and sha(scores.REPORT) == pin
    meta = read(scores.REPORT)
    assert meta["code"] == scores.code() and sha(scores.HISTORY) == meta["exposure"]
    assert sha(scores.flow.FREEZE) == meta["freeze"]
    rows = list(load_rows(scores.SCORES, meta["scores"]))
    assert len(rows) == meta["n"]
    summary = calculate(rows)
    decision = gate(summary)
    archive_doc = read(scores.old.RESULT)
    prior = archive_doc["stats"]
    # The old both-language aggregate contained complete-answer measures
    # but omitted whether both requests returned any page. Recover it from
    # the two original case records, pairing by ordinal.
    originals = defaultdict(dict)
    for row in load_rows(scores.old.SCORES, archive_doc["scores"]):
        route = row["tag"]["route"]
        if route in ("direct-en", "direct-zh"):
            number = row["tag"]["ordinal"]
            assert route not in originals[number]
            originals[number][route] = row["scores"]
    assert (
        all(len(z) == 2 for z in originals.values())
        and len(originals) == prior["both_languages"]["title"]["n"]
    )
    for part, values in summary["repeated"].items():
        for key, item in values.items():
            if (part, key) == ("both_languages", "returned"):
                for arm in METHODS[:2]:
                    assert item["total"][arm] == sum(
                        all(x[arm]["returned"] for x in p.values()) for p in originals.values()
                    )
            else:
                assert all(item["total"][arm] == prior[part][key]["hits"][arm] for arm in METHODS[:2])
    write(
        REPORT,
        dict(
            analysis=sha(__file__),
            measurements=pin,
            freeze=meta["freeze"],
            seed=SEED,
            draws=10000,
            **summary,
            decision=decision,
            cost=receipt(cg, start),
        ),
    )
    print(sha(REPORT), decision, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
