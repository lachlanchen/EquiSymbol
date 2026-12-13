"""Resolve every emitted picture, answer, lookup and stop before scoring either task set."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import numpy as np

from radial.stream_edition import bind_plain, bind_page, portfolio
from research import grade_stream_excerpts as old
from research import emit_stream_order as trial
from research import grade_stream_dialogue as earlier
from research import stream_excerpt_panel as panel
from research import stream_excerpt_sources as docs
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows
from research.stream_history_pairs import h
from research.stream_legend import read, write, sha

qs = trial.qs
RESULT = qs.PUB / "result.json"
PRIVATE = qs.PRIVATE / "graded"
BASE = "819897a6d4f1d48b9555e80a07437fa8477acb31807b571503bfb3633cfe9532"
POLICIES = old.POLICIES
ARMS = trial.ARMS
restore_answer = old.restore_answer


def checks():
    if not __debug__ or sha(old.RESULT) != BASE or sha(qs.PUB.parent / "recount.json") != qs.PREVIOUS:
        raise ValueError("Changed regression comparison")
    return old.fixed() | {
        str(p): sha(p)
        for p in ("research/grade_stream_order.py", "research/grade_stream_excerpts.py", old.RESULT)
    }


def unpack(joint, arm, pack, release, trace, folder):
    """Resolve actual lookups. Every text and drawing is decoded from the action tape."""
    requests, records, pages, original = release
    visits, additional, answers, extra = trace
    prompts = original + additional
    root = trial.locations(arm, pack)
    fresh = pack == "fresh"
    qr = qs.FOLDER if fresh else docs.FOLDER
    idx = {}
    prepared = []
    for j, record in enumerate(pages + extra):
        path = docs.FOLDER if j < len(pages) else root
        cells = docs.reopen(joint, path, record["sha"])
        line, images = docs.inspect(cells)
        assert [g.digest for g in images] == record["bank"]
        indices = tuple(idx.setdefault(g.digest, len(idx)) for g in images)
        prepared.append((line, indices, images))
    keys = []
    ask = []
    physical = {}
    titles = []
    stack, books = docs.openbooks()
    with stack:
        for i, (request, visit) in enumerate(zip(requests, visits, strict=True)):
            query = docs.reopen(joint, qr, request["packet"]).project()
            ask.append(query)
            expected = bind_plain(joint.alphabet.encode, query, title=True)
            call = visit["call"]
            assert visit["index"] == request["index"] == call["id"] == i
            assert tuple(request["lookup"]) == expected.prompt
            name = restore_answer(joint, call, expected.prompt, (), [], 96)
            literal = name["raw"] if name["valid"] and name["stop"] == "eos" else None
            assert visit["selection"] == literal
            record = records[request["article"]]
            shelf = books[record["repository"]]
            found = shelf.lookup(literal)
            actual = h(found.text()) if found else None
            assert visit["record"] == actual
            same = actual == record["record"]
            assert visit["equivalent"] == same
            a = visit["article"]
            assert (a == record["given"]) if same else a >= len(pages)
            assert (pages + extra)[a]["record"] == actual
            if a not in physical:
                artwork = portfolio(found) if found else ()
                reference = panel.previous.views(shelf, artwork) if artwork else ()
                assert [earlier.picture(g) for g in reference] == [
                    earlier.picture(g) for g in prepared[a][2]
                ]
                physical[a] = actual
            assert physical[a] == actual
            keys.append((same, literal))
            titles.append(name)
    complete = {}
    written = []
    for j, (request, call) in enumerate(zip(prompts, answers, strict=True)):
        i = request["index"]
        key = i, request["view"]
        page = request["article"]
        spec = requests[i]
        article = spec["article"]
        if key[1] == "donor":
            assert spec["set"] in ("history", "alternate")
            assert page == records[(article + 1) % sum(rec["new"] for rec in records)]["given"]
        elif key[1] == "consult":
            assert j >= len(original) and not visits[i]["equivalent"] and page == visits[i]["article"]
        else:
            assert page == records[article][key[1]]
        assert call["id"] == j and key not in complete
        line, indices, images = prepared[page]
        args = bind_page(joint.alphabet.encode, ask[i], line)
        assert tuple(request["prompt"]) == args.prompt
        cap = 112 if spec["set"] in ("dev", "test") else 256
        decoded = restore_answer(joint, call, args.prompt, indices, images, cap)
        complete[key] = j
        written.append(decoded)
        if (j + 1) % 512 == 0:
            print(arm, j + 1, "replayed", flush=True)
    for i, (request, visit) in enumerate(zip(requests, visits, strict=True)):
        if visit["equivalent"]:
            assert (i, "consult") not in complete
            complete[i, "consult"] = complete[i, "given"]
        assert all(
            (i, k) in complete
            for k in (POLICIES if request["set"] in ("history", "alternate") else POLICIES[:2])
        )
    assert len(complete) == len(original) + len(visits)
    s = save_rows(
        folder / (arm + "-" + pack + ".jsonl.gz"),
        (
            dict(phase=phase, id=i, **r)
            for phase, rows in (("title", titles), ("reply", written))
            for i, r in enumerate(rows)
        ),
    )
    summary = dict(
        titles=len(titles),
        replies=len(written),
        logical=len(complete),
        images=sum(len(a["images"]) for a in written),
        title_stops=dict(Counter(r["stop"] for r in titles)),
        reply_stops=dict(Counter(r["stop"] for r in written)),
        cells=sum(r["cells"] for r in titles + written),
        ledger=s,
    )
    return ask, keys, written, complete, summary


def fresh_score(release, unpacked, main):
    requests, records, _, _ = release
    grades = []
    for arm, (ask, titles, written, index, _) in unpacked.items():
        for i, (row, text, (same, literal)) in enumerate(zip(requests, ask, titles, strict=True)):
            j, remainder = divmod(i, 6)
            z, t = divmod(remainder, 3)
            assert i == row["index"] and row["set"] == "alternate" and row["article"] == j
            who = main[j]
            assert who["index"] == j and who["head"] in text and who["record"] == records[j]["record"]
            for mode in POLICIES:
                r = index[i, mode]
                answer = written[r]
                entry = same if mode == "consult" else mode != "donor"
                g = old.history(who, min(t, 1), answer, entry)
                if mode == "consult":
                    g["title"] = literal == who["head"]
                if t == 2:
                    standalone = g["requested"] and g["valid"] and g["eos"]
                    g["unconditional"] = standalone
                    g["main"] = entry and standalone
                    g["illustrated"] = g["main"] and g["named"] and g["pictures"]
                grades.append(
                    dict(
                        arm=arm,
                        selection=mode,
                        cohort="plain" if t == 2 else "fresh",
                        question=i,
                        family=j,
                        language=z,
                        task=t,
                        reply=r,
                        grade=g,
                        prior=who["prior"],
                        clipped=who["clipped"],
                        pictures=len(who["pictures"]),
                    )
                )
    return grades


def interval(x, y, draws):
    assert len(x) == len(y) == draws.shape[1] and x.ndim == y.ndim == 1
    d = x.astype("i1") - y.astype("i1")
    n = len(d)
    diff = np.bincount(d + 1, minlength=3)
    lo, hi = np.quantile(d[draws].mean(1), [0.025, 0.975])
    return dict(
        n=n,
        gains=int(diff[2]),
        losses=int(diff[0]),
        delta=float(d.mean()),
        interval=[float(lo), float(hi)],
    )


def group_shape(rows, kind):
    bits = {}
    for r in rows:
        j = (
            (r["family"], r["task"])
            if kind in ("dev", "test")
            else (r["family"], r["language"], r["task"])
        )
        assert j not in bits
        bits[j] = r["grade"]
    families = sorted(set(k[0] for k in bits))
    fields = sorted(bits[next(iter(bits))])
    if kind in ("dev", "test"):
        keys = [(i, t) for i in families for t in (0, 1)]
        shape = len(families), 1, 2
    else:
        tasks = (2,) if kind == "plain" else (0, 1)
        keys = [(i, z, k) for i in families for z in range(2) for k in tasks]
        shape = len(families), 2, len(tasks)
    assert set(keys) == set(bits) and all(set(g) == set(fields) for g in bits.values())
    return families, {f: np.array([bits[k][f] for k in keys], bool).reshape(shape) for f in fields}


def aggregate(rows, kind):
    labels = ("all",) if kind in ("dev", "test") else old.LANGS
    policies = POLICIES if kind in ("history", "fresh", "plain") else POLICIES[:2]
    metrics = {}
    vectors = {}
    families = None
    for arm in ARMS:
        metrics[arm] = {}
        for policy in policies:
            subset = [r for r in rows if r["arm"] == arm and r["selection"] == policy]
            ids, views = group_shape(subset, kind)
            if families is None:
                families = ids
            assert families == ids
            metrics[arm][policy] = {}
            for key, x in views.items():
                info = {}
                for z, lang in enumerate(labels):
                    pair = x[:, z, :]
                    both = pair.all(1)
                    info[lang] = dict(
                        each=pair.sum(0).tolist(), total=int(pair.sum()), complete=int(both.sum())
                    )
                    if key == "main":
                        vectors[arm, policy, lang] = both
                metrics[arm][policy][key] = info
    n = len(families)
    draws = np.random.Generator(np.random.PCG64(qs.SEED)).integers(n, size=(10000, n))
    contrasts = {}
    for a, b in (("early", "late"), ("late", "inherited"), ("early", "inherited")):
        contrasts[a + "_minus_" + b] = {
            p: {z: interval(vectors[a, p, z], vectors[b, p, z], draws) for z in labels} for p in policies
        }
    return dict(families=n, readers=metrics, paired=contrasts)


def report(rows):
    results = {}
    for kind in ("history", "fresh", "plain", "order", "dev", "test"):
        series = [r for r in rows if r["cohort"] == kind]
        info = aggregate(series, kind)
        if kind in ("history", "fresh", "plain"):
            info["strata"] = {
                tag: aggregate([r for r in series if func(r)], kind)
                for tag, func in {
                    "unfitted": lambda r: not r["prior"],
                    "familiar": lambda r: r["prior"],
                    "one": lambda r: r["pictures"] == 1,
                    "many": lambda r: r["pictures"] > 1,
                }.items()
            }
        results[kind] = info
    return results


def decision(metrics, baseline):
    q = metrics["fresh"]["paired"]["early_minus_late"]["consult"]
    if all(q[z]["interval"][0] > 0 for z in old.LANGS):
        best = "early"
    elif all(q[z]["interval"][1] < 0 for z in old.LANGS):
        best = "late"
    else:
        best = None

    def count(kind, arm, z, view="consult"):
        return metrics[kind]["readers"][arm][view]["main"][z]["complete"]

    flags = {}
    for arm in ("late", "early"):
        checks = {}
        for z in old.LANGS:
            for name in ("history", "fresh"):
                n = metrics[name]["families"]
                checks[name + "_" + z + "_complete"] = count(name, arm, z) * 10 >= 7 * n
                checks[name + "_" + z + "_moved"] = (
                    20 * (count(name, arm, z, "given") - count(name, arm, z, "moved")) <= n
                )
            old_right = baseline["order"]["counts"]["prior"]["given"]["main"]["both"][z]["right"]
            checks["order_" + z] = (
                20 * (old_right - count("order", arm, z, "given")) <= metrics["order"]["families"]
            )
        for name in ("dev", "test"):
            checks[name] = (
                20 * (count(name, "inherited", "all") - count(name, arm, "all"))
                <= metrics[name]["families"]
            )
        flags[arm] = dict(checks=checks, met=all(checks.values()))
    return dict(
        preferred=best,
        retention=flags,
        eligible_for_browser=bool(best and flags[best]["met"]),
        requires_browser=True,
    )


def validate_old(info, previous):
    for kind in ("dev", "test", "order", "history"):
        earlier = previous[kind]
        new = info[kind]
        assert new["families"] == earlier["families"]
        for view, observed in new["readers"]["inherited"].items():
            for z, score in observed["main"].items():
                truth = earlier["counts"]["continued"][view]["main"]["both"]
                if z != "all":
                    truth = truth[z]
                assert truth["right"] == score["complete"] and truth["n"] == new["families"]


def main(pin):
    t = perf_counter()
    cg = cpu()
    fixed = checks()
    assert not RESULT.exists() and not PRIVATE.exists()
    meta, inputs, traces = trial.verified(pin)
    joint = docs.language()[1]
    with TemporaryDirectory(dir=qs.PRIVATE) as temp:
        root = Path(temp)
        outputs = {
            pack: {a: unpack(joint, a, pack, inputs[pack], traces[a, pack], root) for a in ARMS}
            for pack in trial.PACKS
        }
        verification = {p: {a: v[-1] for a, v in items.items()} for p, items in outputs.items()}
        # Both archived and all fresh outputs have now been restored through the glyph channel.
        keys = old.verifiable()
        grades = old.score(inputs["original"], outputs["original"], keys)
        grades.extend(fresh_score(inputs["fresh"], outputs["fresh"], keys[0][1]))
        assert len(grades) == 3 * (1280 * 4 + 2 * (1024 + 384) + qs.NEW * 4)
        storage = save_rows(root / "ledger.jsonl.gz", grades)
        results = report(grades)
        previous = read(old.RESULT)["metrics"]
        validate_old(results, previous)
        action = decision(results, previous)
        assert checks() == fixed
        body = dict(
            bindings=fixed,
            freeze=pin,
            fits=meta["fits"],
            bootstrap=dict(seed=qs.SEED, repeats=10000),
            replay=verification,
            grades=storage,
            n=len(grades),
            metrics=results,
            decision=action,
            cost=receipt(cg, t),
        )
        root.rename(PRIVATE)
    write(RESULT, body)
    for name in ("history", "fresh", "plain", "order"):
        print(name, {k: v["consult"]["main"] for k, v in results[name]["readers"].items()})
    print("decision", action, "digest", sha(RESULT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
