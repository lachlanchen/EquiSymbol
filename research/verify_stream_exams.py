"""Recount the free and supplied-alternative results from archived outputs. Never call a model."""

from __future__ import annotations
from collections import Counter, defaultdict
from decimal import Decimal
from time import perf_counter
import re
import math
import string
import unicodedata as ud
import numpy as np

from research import grade_stream_choices as c, grade_stream_replies as r
from research.stream_exam_kit import MINI, native_codec, mini_codec, read, write, sha, load_rows, PUBLIC
from radial.stream_codec import END, LIMIT
from research.emit_stream_inline import cpu, receipt

C = "b0d33b2ab30018934c9efd58e18427850d047bc85450ed3f737380c33ea96844"
R = "61c38ae91ff0353e7074744419b3f33d2f15d6d2473943bbf0ca41ae764c7200"
CS = "9992c025187f2d4c0395eb4c7f14eddbf3f1c523e14fbab92316fc8069d3a15f"
RS = "74514c4022f25f3d9b2c8d3725bdb0b6e4d8dca1136506780e4ea637b0c83f6c"
OUT = PUBLIC / "verification.json"


def accepted(obs, codec, ismini):
    stream = obs["ids"]
    assert len(stream) == len(obs["logps"]) and len(stream) > 0
    end = codec.end if ismini else END
    assert end not in stream[:-1]
    control = not ismini and stream[-1] >= LIMIT
    closed = stream[-1] == end
    flag = "eos" if closed else ("control" if control else "cap")
    assert flag == obs["stop"]
    raw = stream if flag == "cap" else stream[:-1]
    if not ismini:
        assert all(0 <= x < LIMIT for x in raw)
    try:
        visible = codec.decode(raw)
        valid = not ismini or "\ufffd" not in visible
    except UnicodeDecodeError:
        visible = codec.decode(raw, errors="replace")
        valid = False
    assert visible == obs["text"] and valid == obs["valid_utf8"]
    return visible.strip() if valid else "", valid and closed


def draws(pairs, delta, seed, stored):
    # Sample counts per cluster and multiply by its total contribution.
    keys = sorted(set(pairs))
    index = {s: i for i, s in enumerate(keys)}
    unit = np.array([index[a] for a in pairs])
    diff = np.array(list(delta.values()), dtype=np.float64)
    sums = np.array([np.bincount(unit, weights=vals) for vals in diff])
    counts = np.bincount(unit)
    n = len(keys)
    rng = np.random.Generator(np.random.PCG64(seed))
    values = []
    for i in range(0, 10000, 80):
        idx = rng.integers(n, size=(80, n))
        freq = np.bincount((idx + np.arange(80)[:, None] * n).ravel(), minlength=80 * n).reshape(80, n)
        values.append((freq @ sums.T) / (freq @ counts)[:, None])
    ci = np.quantile(np.vstack(values), [0.025, 0.975], axis=0)
    for j, k in enumerate(delta):
        item = stored[k]
        assert (item["gains"], item["losses"]) == (int(np.sum(diff[j] > 0)), int(np.sum(diff[j] < 0))), k
        assert abs(diff[j].mean() - item["mean"]) < 1e-12
        assert np.max(abs(ci[:, j] - item["ci95"])) < 1e-12
    return len(delta)


def choices():
    receipts, header, selected = c.authenticate(C)
    assert sha(c.REPORT) == CS and selected == "ordinary"
    report = read(c.REPORT)
    assert report["freeze"] == C
    table = report["collections"]
    codes = {False: native_codec(), True: mini_codec()}
    total = Counter()
    overall = defaultdict(Counter)
    checks = {}
    for test in table:
        data = table[test]
        options = [q.labels() for q in c.bank(test)]
        assert len(options) == data["n"]
        signals = {}
        groups = [s["group"] for s in options]
        for arm in data["counts"]:
            digest = receipts[arm, test]["rows"]
            counts = Counter()
            correct = defaultdict(list)
            codec = codes[arm == MINI]
            for a, obs in zip(options, load_rows(c.paths(arm, test)[0], digest), strict=True):
                assert a["index"] == obs["index"] and test == a["collection"] == obs["collection"]
                keys, n = a["keys"], a["n"]
                counts["questions"] += 1
                if arm in ("corpus", selected, MINI):
                    costs = obs["nats"]
                    assert len(costs) == n and all(math.isfinite(x) and x >= 0 for x in costs)
                    total["scored_continuations"] += n
                    for kind in ("score", "norm"):
                        values = sorted(
                            (v if kind == "score" else v / s, i)
                            for i, (v, s) in enumerate(zip(costs, a["lengths"], strict=True))
                        )
                        v, chosen = values[0]
                        correct[kind].append(int(chosen in keys))
                        counts[kind] += int(chosen in keys)
                        counts[kind + "_first"] += chosen == 0
                        counts[kind + "_tied"] += v == values[1][0]
                        counts[kind + "_close"] += values[1][0] - v < 0.001
                if arm == "corpus":
                    continue
                prev = None
                for shift, target in enumerate(
                    ("letter", "rotated") if arm in (selected, MINI) else ("letter",)
                ):
                    x = obs[target]
                    raw, valid = accepted(x, codec, arm == MINI)
                    assert 1 <= len(x["ids"]) <= 8 and (x["stop"] != "cap" or len(x["ids"]) == 8)
                    index = (
                        ord(raw) - 65 if valid and len(raw) == 1 and "A" <= raw <= chr(64 + n) else None
                    )
                    real = (index + shift) % n if index is not None else None
                    right = real in keys
                    counts[target] += right
                    counts[target + "_first"] += index == 0
                    counts[target + "_emitted"] += index is not None
                    counts[target + "_" + x["stop"]] += 1
                    correct[target].append(int(right))
                    total["free_letters"] += 1
                    if prev:
                        old, option, ok = prev
                        both = real is not None and option is not None
                        counts["both_valid"] += both
                        counts["both_correct"] += right and ok
                        counts["changed_letter"] += index != old
                        counts["changed_choice"] += real != option
                        counts["changed_choice_both_valid"] += both and real != option
                        correct["both"].append(int(right and ok))
                    prev = index, real, right
            assert dict(counts) == data["counts"][arm], (test, arm)
            signals[arm] = {k: np.array(v) for k, v in correct.items()}
            overall[arm].update(counts)
        a, m, b, h, d = (signals[k] for k in ("ordinary", MINI, "corpus", "address", "disabled"))
        k = "score" if test == "boolq" else "norm"
        deltas = {
            "corpus-mini": b[k] - m[k],
            "selected-corpus": a[k] - b[k],
            "selected-mini": a["letter"] - m["letter"],
            "selected-ordinary": a["letter"] - a["letter"],
            "address-ordinary": h["letter"] - a["letter"],
            "address-disabled": h["letter"] - d["letter"],
            "selected-mini-both": a["both"] - m["both"],
            "selected-rotation": a["letter"] - a["rotated"],
            "mini-rotation": m["letter"] - m["rotated"],
        }
        total["paired_intervals"] += draws(groups, deltas, 523101, data["comparisons"])
        request = {k: c.requests(header, k, test) for k in ("native", MINI)}
        for j, name in enumerate((k, "letter", "rotated")):
            ids = [
                i for i in range(len(options)) if not any(q[i]["removed"][j] for q in request.values())
            ]
            assert data["common"][name] == dict(
                n=len(ids),
                hits={arm: int(g[name][ids].sum()) for arm, g in signals.items() if name in g},
            )
        total["questions"] += len(options)
        chance = np.mean([len(o["keys"]) / o["n"] for o in options])
        assert abs(chance - data["chance"]) < 1e-12
        checks[test] = dict(
            primary=k,
            counts={arm: int(v[k].sum()) for arm, v in signals.items() if k in v},
            n=len(options),
            chance=chance,
        )
        print(test, counts["questions"], flush=True)
    return dict(checked=total, overall=overall, collections=checks)


def num(s):
    q = ud.normalize("NFKC", s).strip()
    if re.fullmatch(r"[-+]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?", q):
        return Decimal(q.replace(",", ""))


def ngrams(actual, truth):
    a, b = [" ".join(s.casefold().split()) for s in (actual, truth)]
    values = []
    for width in range(1, min(6, len(b)) + 1):
        x, y = (Counter(zip(*(v[i:] for i in range(width)))) for v in (a, b))
        hit = sum(min(y[t], v) for t, v in x.items())
        values.append(5 * hit / (4 * sum(y.values()) + sum(x.values())))
    return sum(values) / max(1, len(values))


def tokens(s, z):
    t = "".join(v for v in s.lower() if not (v in string.punctuation or ud.category(v)[0] == "P"))
    if z == "zh":
        return "".join(" " + v + " " if 0x4E00 <= ord(v) <= 0x9FA5 else v for v in t).split()
    return [v for v in re.sub(r"\b(a|an|the)\b", " ", t).split()]


def metrics(a, text, ok):
    ans = a["answers"]
    t = a["task"]
    if t == "mgsm":
        assert num(ans[0]) is not None
        return dict(
            exact=int(ok and num(text) == num(ans[0])),
            numeric=int(ok and num(text) is not None),
            correct_content=int(num(text) == num(ans[0])),
        )
    if t == "numbers":
        return dict(
            exact=int(ok and text == ans[0]), numeric=int(ok and text.isdigit() and text.isascii())
        )
    if t == "translate":
        return dict(exact=int(ok and text == ans[0].strip()), chrf=ngrams(text, ans[0]))
    z = a["language"]
    out = tokens(text, z)
    refs = [tokens(s, z) for s in ans]
    f = 0.0
    if out:
        for y in refs:
            hit = sum(min(Counter(out)[v], n) for v, n in Counter(y).items())
            f = max(f, (2.0 * hit) / (len(out) + len(y)))
    return dict(
        exact=int(ok and bool(out) and out in refs),
        f1=f if ok else 0.0,
        content_f1=f,
        literal=int(ok and text in [s.strip() for s in ans]),
        extract=int(ok and bool(text) and text in a["source"]),
    )


def aligned(batch, tag):
    def labels(a):
        z, t = a["language"], a["task"]
        if t == "translate":
            return {f"{z}/{a['origin']}"}
        if t == "numbers":
            return {z, f"{z}/{a['op']}/{a['band']}"}
        if t in ("grounded", "paired", "mlqa"):
            result = {f"{z}/{a['mode']}"}
            if t == "grounded":
                result.add(f"{z}/{a['origin']}/{a['mode']}")
            return result
        return {z}

    return [i for i, a in enumerate(batch) if tag in labels(a)]


def label_deltas(values):
    delta = {
        "address-ordinary": values["address"] - values["ordinary"],
        "selected-mini": values["ordinary"] - values[MINI],
        "address-disabled": values["address"] - values["disabled"],
    }
    if "corpus" in values:
        delta["selected-corpus"] = values["ordinary"] - values["corpus"]
    return delta


def free():
    samples, head, chosen, checked = r.authenticate(R)
    assert sha(r.REPORT) == RS and chosen == "ordinary"
    report = read(r.REPORT)
    assert report["freeze"] == R and report["checked"] == checked
    prompts = r.labels(head)
    counts = Counter()
    decode = {False: native_codec(), True: mini_codec()}
    for task, items in report["sets"].items():
        batch = prompts[task]
        measures = defaultdict(list)
        for model, groups in samples.items():
            if task not in groups:
                continue
            raw = read(r.path(model, task)[2])
            for a, record, obs in zip(
                batch, groups[task], load_rows(r.path(model, task)[0], raw["rows"]), strict=True
            ):
                text, ok = accepted(obs["response"], decode[model == MINI], model == MINI)
                assert a["id"] == record["id"] == obs["id"] and text == record["text"]
                counts["replies"] += 1
                counts["tokens"] += len(obs["response"]["ids"])
                m = metrics(a, text, ok)
                m["eos"] = int(record["stop"] == "eos")
                m["cap"] = int(record["stop"] == "cap")
                m["truncated"] = int(obs["lost"] > 0)
                measures[model].append(m)
        all_scores = {}
        all_units = {}
        for tag, item in items.items():
            if tag == "bilingual":
                continue
            indices = aligned(batch, tag)
            units = [str(batch[i]["unit"]) for i in indices]
            assert len(indices) == item["n"] and len(set(units)) == item["units"], (task, tag)
            firsts = list(dict.fromkeys(units))
            table = defaultdict(dict)
            for model, entries in measures.items():
                values = {k: np.array([entries[i][k] for i in indices]) for k in entries[0]}
                if task == "translate":
                    wrong = np.array(
                        [
                            ngrams(samples[model][task][i]["text"], batch[j]["answers"][0])
                            for i, j in zip(indices, indices[1:] + indices[:1])
                        ]
                    )
                    values["wrong"] = wrong
                    values["delta"] = values["chrf"] - wrong
                if task in ("mlqa", "grounded", "paired"):
                    correct = Counter(k for k, v in zip(units, values["exact"]) if v)
                    assert set(Counter(units).values()) == {2}
                    values["both"] = np.array([int(correct[k] == 2) for k in firsts])
                for metric, v in values.items():
                    aggregate = float(v.mean()) if v.dtype.kind == "f" else int(v.sum())
                    assert abs(aggregate - item["arms"][model][metric]) < 1e-12, (
                        task,
                        tag,
                        metric,
                        model,
                    )
                    counts["metrics"] += 1
                    table[metric][model] = v
            for name, contrasts in item["comparisons"].items():
                delta = label_deltas(table[name])
                if name == "chrf":
                    delta.update({k + "-rotated": v for k, v in table["delta"].items()})
                counts["paired_intervals"] += draws(
                    firsts if name == "both" else units, delta, 523102, contrasts
                )
            all_scores[tag] = table
            all_units[tag] = units
        for tag, item in items.items():
            if tag == "bilingual":
                assert all_units["en"] == all_units["zh"]
                both = {
                    k: v * all_scores["zh"]["exact"][k] for k, v in all_scores["en"]["exact"].items()
                }
                assert item["both"] == {k: int(w.sum()) for k, w in both.items()}
                counts["paired_intervals"] += draws(
                    all_units["en"], label_deltas(both), 523102, item["comparisons"]
                )
            elif "intact_minus_exchange" in item:
                other = tag.replace("/intact", "/exchanged")
                groups = all_units[tag]
                assert groups == all_units[other]
                for measure, values in item["intact_minus_exchange"].items():
                    delta = {
                        k: v - all_scores[other][measure][k] for k, v in all_scores[tag][measure].items()
                    }
                    counts["paired_intervals"] += draws(
                        list(dict.fromkeys(groups)) if measure == "both" else groups,
                        delta,
                        523102,
                        values,
                    )
        print(task, counts, flush=True)
    return dict(checked=counts)


def main():
    assert not OUT.exists() and __debug__
    t = perf_counter()
    cg = cpu()
    result = dict(choices=choices(), free=free())
    write(
        OUT,
        dict(
            program=sha(__file__),
            multiple_choice=C,
            multiple_result=CS,
            replies=R,
            reply_result=RS,
            **result,
            cost=receipt(cg, t),
        ),
    )
    print("verified", sha(OUT))


if __name__ == "__main__":
    main()
