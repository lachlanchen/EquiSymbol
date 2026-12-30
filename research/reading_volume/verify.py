"""Recount the pixel-aligned answers and rebuild the document bootstrap by indexing."""

import json
import math
import re
import sys
import unicodedata as uc
from zipfile import ZipFile
from statistics import median
import numpy as np

from . import join, study as s
from .study import c
from research.paired_type import source

POLICIES = ("first", "match", "sweep", "three", "one", "uniform", "exchange")
PAIRS = (
    "sweep-uniform",
    "sweep-match",
    "sweep-exchange",
    "sweep-first",
    "sweep-one",
    "three-sweep",
    "three-match",
    "one-match",
)
STAT = (
    "f1",
    "exact",
    "delivered",
    "unknown",
    "quoted",
    "bank",
    "found",
    "on_selected",
    "on_winner",
    "windows",
)


def stream(text, lang):
    return re.findall(
        r"[^\W_]+" if lang == "en" else r"[^\W_]",
        uc.normalize("NFKC", text or "").casefold(),
    )


def marks(obs, keys, lang):
    text = stream(obs, lang)
    if not text:
        return False, 0.0
    truth = False
    score = 0.0
    for r in keys:
        target = stream(r, lang)
        truth = truth or text == target
        shared = sum(min(text.count(x), target.count(x)) for x in set(text))
        score = max(score, 2.0 * shared / (len(target) + len(text)))
    return truth, score


def tokens(z, record, lang):
    from equisymbol.visible_reply import Carrier
    from radial.ilm.tokens import lexicon

    tag = record["marks"]
    buf = z.read(tag["sha"])
    assert c.digest(buf) == tag["sha"]
    chars = Carrier.receive(lexicon(), buf).characters
    text = "".join(ch if ch is not None else "\x00" for ch in chars)
    return [" " + " ".join(stream(p, lang)) + " " for p in text.split("\x00")]


def close(x, y):
    global delta
    assert math.isfinite(x) and math.isfinite(y)
    delta = max(delta, abs(x - y))
    assert math.isclose(x, y, rel_tol=1.0e-11, abs_tol=5.0e-10), (x, y)


delta = 0.0


def verify_runs(summary, pages, labels, closure, arm, lang, clocks):
    name = arm + "-" + lang
    run = s.read(name, closure["releases"][name])
    entries = {
        (q["position"], m): q["answers"][m]
        for d in pages
        for q in d["rows"]
        for m in POLICIES
    }
    assert len(entries) == 7 * len(labels)
    lags = {"sweep": [], "three": []}
    check = {m: 0 for m in POLICIES}
    groups = {d["article"]: d for d in pages}
    assert list(groups) == list(range(len(pages)))
    with ZipFile(s.file(run, name + ".zip")) as archive:
        for i, item in enumerate(s.rows(run, name + ".jsonl.gz")):
            g = pages[i]
            assert g["key"] == item["key"] and item["language"] == lang
            assert [q["position"] for q in g["rows"]] == [
                q["position"] for q in item["records"] if not q["other"]
            ]
            valid = [page["index"] for page in item["pages"]]
            views = {x["index"]: tokens(archive, x, lang) for x in item["pages"]}
            for k, trial in enumerate(item["records"]):
                j = trial["position"]
                orig = labels[j]
                assert orig["_id"] == trial["id"]
                assert (
                    c.digest(orig["context"])
                    == pages[i - 1 if trial["other"] else i]["key"]
                )
                ref = orig["answers"]
                keys = [
                    " " + " ".join(stream(t, lang)) + " "
                    for t in ref
                    if stream(t, lang)
                ]
                found = [
                    idx
                    for idx, runs in views.items()
                    if any(r in p for r in keys for p in runs)
                ]
                info = trial["report"]
                if i < 12 and k == 0 and "timed" in info:
                    for mode in lags:
                        lags[mode].append(info["timed"][mode])
                for action, stamp in trial["answers"].items():
                    mode = "exchange" if trial["other"] else action
                    x = entries.pop((j, mode))
                    check[mode] += 1
                    assert x["ink"] == stamp.get("ink", {}).get("sha")
                    exact, n = marks(stamp.get("ink", {}).get("text"), ref, lang)
                    close(x["f1"], n)
                    assert x["exact"] == exact
                    ok = stamp["stop"] == "complete"
                    bank = ok and stamp["decision"]["word"] is not None
                    assert (
                        x["delivered"] == ok
                        and x["bank"] == bank
                        and x["quoted"] == (ok and not bank)
                    )
                    assert x["windows"] == stamp.get("windows", 0)
                    assert x["unknown"] == bool(stamp.get("ink", {}).get("unknown"))
                    assert x["found"] == bool(found) and x["pages"] == found
                    assert x["on_winner"] == (stamp.get("page") in found)
                    order = stamp.get("decision", {}).get("order", [])
                    assert x["on_selected"] == bool(
                        set(found) & {valid[i] for i in order}
                    )
                    rank = None
                    if ok:
                        close(x["probability"], stamp["decision"]["probability"])
                        priors = dict(zip(valid, info["weights"], strict=True))
                        ranked = sorted(valid, key=priors.get, reverse=True)
                        if found:
                            rank = 1 + min(ranked.index(p) for p in found)
                    assert x["rank"] == rank
    assert not entries and all(total == len(labels) for total in check.values())
    for mode, delay in lags.items():
        assert len(delay) == clocks["measured"]
        if delay:
            close(median(delay), clocks[mode]["median"])
    return sum(check.values())


def test_tables(parts, read):
    rng = np.random.default_rng(30270121)
    data = {}
    samples = {}
    exact = {}
    for lang, v in parts.items():
        d = read["summary"][lang]
        rows = [q for group in v for q in group["rows"]]
        n = len(v)
        ids = rng.integers(0, n, (10000, n))
        assert d["articles"] == n and d["questions"] == len(rows)
        exact[lang] = {}
        data[lang] = {}
        samples[lang] = ids
        for mode in POLICIES:
            record = d["modes"][mode]

            def answer(q):
                return q["answers"][mode]

            assert record["all_exact"] == sum(
                min(answer(q)["exact"] for q in g["rows"]) for g in v
            )
            exact[lang][mode] = sum(answer(q)["exact"] for q in rows)
            means = []
            for name in STAT:
                total = math.fsum(answer(q)[name] for q in rows)
                docs = [
                    math.fsum(answer(q)[name] for q in g["rows"]) / len(g["rows"])
                    for g in v
                ]
                close(total, record["total"][name])
                close(total / len(rows), record["raw"][name])
                close(math.fsum(docs) / n, record["articles"][name])
                means.append(docs)
            data[lang][mode] = np.asarray(means).T

    def count(values, label):
        p = read["paired"][label][pair]
        for i, member in enumerate(STAT):
            chunk = values[1:, i].copy()
            chunk.sort()
            close(p[member]["point"], values[0, i])
            close(p[member]["low"], 0.025 * chunk[249] + 0.975 * chunk[250])
            close(p[member]["high"], 0.975 * chunk[9749] + 0.025 * chunk[9750])

    for pair in PAIRS:
        a, b = pair.split("-")
        both = []
        for lang in s.LANG:
            contrasts = data[lang][a] - data[lang][b]
            # Direct row indexing, without the original frequency matrix.
            repeated = np.concatenate(
                [contrasts[r].mean(axis=1) for r in np.array_split(samples[lang], 40)]
            )
            total = np.vstack([contrasts.mean(0), repeated])
            count(total, lang)
            both.append(total)
        count(sum(both) * 0.5, "equal")
    return exact


def approval(report, clocks):
    p = report["paired"]
    passed = all(
        p["equal"][pair]["f1"]["low"] > 0 for pair in ("sweep-uniform", "sweep-match")
    )
    quick = True
    for lang in s.LANG:
        summary = report["summary"][lang]
        passed &= p[lang]["sweep-match"]["f1"]["point"] >= -0.02
        passed &= p[lang]["sweep-exchange"]["f1"]["low"] > 0
        passed &= (
            summary["modes"]["sweep"]["total"]["delivered"] * 100
            >= 95 * summary["questions"]
        )
        quick &= p[lang]["three-sweep"]["f1"]["low"] > -0.02
        item = clocks[lang]
        quick &= (
            item["measured"] == 12 and item["sweep"]["median"] > item["three"]["median"]
        )
    assert (
        passed == report["decision"]["sweep"]
        and (quick and passed) == report["decision"]["three"]
    )
    return dict(sweep=passed, three=passed and quick)


def main(pin):
    t, b = s.begin(
        "check", s.R / "verify.py", s.R / "grade.py", c.check(s.path("result"), pin)
    )
    grade = s.read("result", pin)
    closure = join.joined(grade["closure"])
    with ZipFile(c.check(source.FILE, source.SHA)) as raw:
        refs = {
            lang: list(
                map(
                    json.loads,
                    raw.read("data/multifieldqa_" + lang + ".jsonl").splitlines(),
                )
            )
            for lang in s.LANG
        }
    ledger = list(s.rows(grade, "scores.jsonl.gz"))
    assert len(ledger) == 3 * 254 and grade["primary"] == "pair"
    calls = intervals = 0
    yes = {}
    hits = {}
    for arm in s.ARMS:
        both = {
            lang: [d for d in ledger if d["lang"] == lang and d["arm"] == arm]
            for lang in s.LANG
        }
        report = grade["assessments"][arm]
        filtered = {k: [g for g in docs if g["clean"]] for k, docs in both.items()}
        hits[arm] = test_tables(both, report)
        intervals += len(STAT) * 3 * len(PAIRS)
        if min(map(len, filtered.values())) > 0:
            test_tables(filtered, report["screened"])
            intervals += len(STAT) * 3 * len(PAIRS)
        else:
            assert report["screened"] is None
        for lang in s.LANG:
            clocks = grade["timing"][arm][lang]
            calls += verify_runs(
                report, both[lang], refs[lang], closure, arm, lang, clocks
            )
        yes[arm] = approval(report, grade["timing"][arm])
        print(arm, calls, delta, flush=True)
    assert calls == 3 * 350 * 7
    s.finish(
        "check",
        t,
        b,
        result=pin,
        calls=calls,
        intervals=intervals,
        maximum=delta,
        agreement=True,
        qualification=yes,
        exact=hits,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
