"""Regrade both ordinary outputs from the actual packets. Redraw every interval."""

from collections import Counter, defaultdict
from functools import lru_cache
import sys
from zipfile import ZipFile
import numpy as np
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from research.bilingual_desk import study as previous
from research.paragraph_arithmetic import grade as scorer
from . import emit, grade, study as s
from .study import calc, c


def lookup():
    metric, key = scorer.score_api()
    data = {}
    for group, passage in scorer.occurrence.annotated().items():
        for raw in passage["qa_pairs"]:
            answers = [
                key(a)[0]
                for a in [raw["answer"], *(raw.get("validated_answers") or [])]
            ]
            answers = [x for x in answers if x[0].strip()]
            multi = (
                bool(raw["answer"]["spans"])
                and len(raw["answer"]["spans"]) == 1
                and not raw["answer"]["number"].strip()
            )
            fresh = scorer.classify(raw, passage, answers)
            data[raw["query_id"]] = (group, answers, multi, fresh)
    article = previous.old.read("reserve", previous.RESERVE)
    labels = {
        r["id"]: r
        for r in previous.old.rows(article, "targets.gz")
        if r["panel"] == "further"
    }
    _, sources = previous.sources()
    accepted = {}
    for row in sources:
        name = row["id"]
        truth = labels[name]
        accepted[name] = {
            "".join(row["passage"][i:j].split()) for i, j in truth["sites"]
        }
    assert len(accepted) == 504 and len(data) == 9536
    return metric, accepted, data


def recount(out, trial, baseline, book):
    metric, accepted, data = lookup()
    known = list(calc.rows(baseline, "assessments.gz"))
    previous_scores = {
        (r["id"], r["mode"]): r for r in previous.rows(book, previous.VOTES)
    }
    items = []
    with ZipFile(s.file(trial, emit.IMAGES)) as z:

        @lru_cache(maxsize=4096)
        def read(raw_id):
            raw = z.read(raw_id)
            assert c.digest(raw) == raw_id
            packed = Carrier.receive(lexicon(), raw)
            assert packed.ink and not packed.corrections
            return None if packed.unidentified else "".join(packed.characters)

        for frozen, t in zip(
            s.rows(trial, emit.DATA), s.rows(out, grade.LEDGER), strict=True
        ):
            for k in ("id", "i", "corpus", "view", "group"):
                assert frozen[k] == t[k]
            n = t["id"]
            source = t["corpus"]
            view = t["view"]
            if source == "drop":
                group, answers, one, extra = data[n]
                assert (
                    group == t["group"] and t["positive"] and bool(t["novel"]) == extra
                )
                assert (t["kind"] == "one_span") == one
                name = (
                    "places"
                    + {"typed": "", "pictured": "_pictured", "moved": "_displaced"}[
                        view
                    ]
                )
                record = known[t["i"]]
                assert (
                    n == record["id"]
                    and t["old"]["em"] == record[name]["em"]
                    and t["old"]["f1"] == record[name]["f1"]
                )
            else:
                old = previous_scores[n, view]
                assert old["positive"] == t["positive"] == bool(accepted[n])
                assert (
                    int(old["success"] and (view == "pictured" or old["positive"]))
                    == t["old"]["em"]
                )
            for model in s.ARMS:
                decision = frozen.get("parts", {}).get(model)
                positive = decision and decision["response"] is not None
                canonical = t[model]
                hit, f1 = 0, 0.0
                if positive:
                    record = decision["response"]
                    v = record["output"]
                    word = read(v["packet"])
                    assert (
                        canonical["packet"] == v["packet"]
                        and word == v["text"]
                        and v["marks"] > 0
                    )
                    assert canonical["status"] == record["operation"]
                    if word is not None:
                        if source == "drop":
                            scored = [metric(word, a) for a in answers]
                            hit, f1 = (max(r[i] for r in scored) for i in (0, 1))
                        else:
                            f1 = hit = int("".join(word.split()) in accepted[n])
                elif decision:
                    assert canonical["status"] == "decline"
                    f1 = hit = int(view == "pictured" and not t["positive"])
                else:
                    assert canonical["status"] == "failed"
                assert canonical["em"] == hit and canonical["f1"] == f1
            items.append(t)
    return items


def confirm(rows, stat):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    assert len(groups) == stat["groups"] and len(rows) == stat["n"]
    for k in ("old", "page", "address"):
        record = stat["score"][k]
        assert sum(r[k]["em"] for r in rows) == record["hits"]
        assert abs(record["f1"] - np.mean([r[k]["f1"] for r in rows])) < 1e-12
        assert sum(r[k]["em"] for r in rows if not r["positive"]) == record["negative"]
        assert record["positive"] + record["negative"] == record["hits"]
        assert record["all_correct"] == sum(
            all(r[k]["em"] for r in batch) for batch in groups.values()
        )
        assert dict(Counter(r[k]["status"] for r in rows)) == record["actions"]
    assert all(
        sum(t["exposed"][k] for t in rows) == stat["overlap"][k]
        for k in stat["overlap"]
    )


def independent(rows, scores, decision):
    rng = np.random.Generator(np.random.PCG64(30270186))
    contrasts = []
    count = 0
    peak = 0.0
    panels = defaultdict(list)
    for row in rows:
        panels[row["corpus"], row["view"]].append(row)

    def check(value, ref):
        nonlocal count, peak
        lo, hi = np.quantile(value[1:], [0.025, 0.975])
        diff = max(
            abs(ref["low"] - lo), abs(ref["high"] - hi), abs(ref["delta"] - value[0])
        )
        assert diff < 1e-12
        peak = max(peak, float(diff))
        count += 1

    names = ["old", "page", "address"]
    for part in ("drop", "en", "zh", "typed"):
        typed = part == "typed"
        r = panels["drop", "typed"] if typed else panels[part, "pictured"]
        b = scores[part]
        confirm(r, b["scores" if typed else "pictured"])
        if not typed:
            second = panels[part, "moved"]
            confirm(second, b["moved"])
            moved = {e["id"]: e for e in second}
        buckets = {g: j for j, g in enumerate(dict.fromkeys(z["group"] for z in r))}
        size = len(buckets)
        ix = [buckets[t["group"]] for t in r]

        def total(f):
            return np.bincount(ix, weights=[f(t) for t in r])

        draws = [np.ones((1, size), dtype=np.int64)]
        for _ in range(100):
            flat = rng.integers(size, size=(100, size))
            counts = np.bincount(
                (flat + np.arange(100)[:, None] * size).reshape(-1),
                minlength=100 * size,
            )
            draws.append(counts.reshape(100, size))
        n = np.concatenate(draws)
        score = {
            k: (n @ total(lambda t: t[k]["em"])) / (n @ total(lambda _: 1))
            for k in names
        }
        bounds = b["intervals"]
        for k in ("page", "address"):
            check(score[k] - score["old"], bounds[k])
        changes = score["address"] - score["page"]
        check(changes, bounds["effect"])
        if not typed:
            contrasts.append(changes)
            for k in names:
                quantity = n @ total(
                    lambda t: t[k]["em"] - moved[t["id"]][k]["em"]
                    if t["positive"]
                    else 0
                )
                check(
                    quantity / (n @ total(lambda t: t["positive"])),
                    bounds[k + "_displacement"],
                )
    change = sum(contrasts) / 3
    check(change, decision["contrast"])
    selected = "address" if np.quantile(change[1:], 0.025) > 0 else "page"
    assert decision["selected"] == selected
    eligible = scores["typed"]["scores"]["score"][selected]["hits"] >= 0.65 * len(
        panels["drop", "typed"]
    )
    for name in ("drop", "en", "zh"):
        b = scores[name]
        actual = b["pictured"]["score"][selected]
        eligible &= (
            actual["hits"]
            >= b["pictured"]["score"]["old"]["hits"] - 0.03 * b["pictured"]["n"]
        )
        eligible &= b["intervals"][selected + "_displacement"]["low"] > 0
        if name != "drop":
            eligible &= actual["negative"] * 2 >= b["pictured"]["groups"]
    assert bool(eligible) == decision["optional"]
    first, second = {}, {}
    for t in sorted(panels["drop", "typed"], key=lambda x: x["i"]):
        if t["kind"] == "one_span":
            first.setdefault(t["group"], t)
        if t["novel"]:
            second.setdefault(t["group"], t)
    paired = first.keys() & second.keys()
    assert scores["mixed"]["n"] == len(paired)
    for key in names:
        hits = sum(first[g][key]["em"] and second[g][key]["em"] for g in paired)
        assert scores["mixed"]["both"][key] == hits
    return count, peak


def main(pin):
    clock, b = s.begin(
        "verification", *grade.dependencies(), s.R / "check.py", s.path("result")
    )
    result = s.read("result", pin)
    assert result["verified"] and result["trials"] == 10000
    _, d, control, dual, _ = grade.open_study(result["freeze"], result["prior"])
    rows = recount(result, d, control, dual)
    assert len(rows) == 11310
    k, peak = independent(rows, result["scores"], result["decision"])
    assert k == 22
    s.finish(
        "verification",
        clock,
        b,
        verified=True,
        result=pin,
        records=len(rows),
        actions=2 * len(rows),
        intervals=k,
        maximum_discrepancy=peak,
        choice=result["decision"]["selected"],
    )


if __name__ == "__main__":
    main(sys.argv[1:])
