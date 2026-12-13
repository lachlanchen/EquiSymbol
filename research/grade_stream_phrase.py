"""Grade visible glyphs, literal titles, page choice and independently graded answer fields."""

from __future__ import annotations
from collections import defaultdict, Counter
import time
import sys
import torch
import numpy as np
from research import grade_stream_spot as ref
from research.stream_phrase_panel import verify, KEY, read, sha, write, normalized, h
from research.emit_stream_phrase import (
    PUB,
    HOME,
    FREEZE,
    cases,
    ARMS,
    settings,
    restore_row,
    save_rows,
    load_rows,
)
from research.emit_stream_inline import cpu, receipt

OUT = PUB / "result.json"
SCORES = HOME / "grades.jsonl.gz"
SEED = 20270105
ORIGINAL = "9c4babc31ca5754c21cfbb9072ed0ace7f596d37ca703ebe721e52dbce155969"


def close(pin):
    assert __debug__ and sha(FREEZE) == pin
    m = read(FREEZE)
    p = m["settings"]
    assert settings(p["panel"], p["fit"]) == p and m["digest"] == h(str(sorted(p.items())))
    todo = cases(p["panel"])
    assert len(todo) == len(m["files"])
    for i, ((tag, body), stamp) in enumerate(zip(todo, m["files"], strict=True)):
        restore_row(i, tag, m["digest"], stamp)
    return m, todo


def summary(seq):
    n = len(seq)
    assert len(set(r["group"] for r in seq)) == n and n
    out = {}
    samples = np.random.Generator(np.random.PCG64(SEED)).integers(n, size=(10000, n))
    for token in seq[0]["scores"][ARMS[0]]:
        v = {k: np.array([int(r["scores"][k][token]) for r in seq]) for k in ARMS}
        stats = {}
        for method in ("spell", "ink"):
            d = v["varied"] - v[method]
            means = d[samples].mean(axis=1)
            stats[method] = dict(
                gain=int((d > 0).sum()),
                loss=int((d < 0).sum()),
                delta=float(d.mean()),
                interval=np.quantile(means, [0.025, 0.975]).tolist(),
            )
        out[token] = dict(n=n, hits={k: int(x.sum()) for k, x in v.items()}, versus=stats)
    return out


def combine(records):
    res = defaultdict(list)
    for x in records:
        res[x["route"]].append(x)
    for prefix in ("", "prior-"):
        for left, r in zip(res[prefix + "first"], res[prefix + "last"], strict=True):
            assert left["group"] == r["group"] and left["i"] == r["i"]
            scores = {
                k: {t: v and r["scores"][k][t] for t, v in left["scores"][k].items()} for k in ARMS
            }
            res[prefix + "both"].append(left | dict(scores=scores))
    result = {}
    for condition, rows in res.items():
        if condition == "browser":
            result[condition] = [
                dict(ordinal=z["i"], available=z["previous"], scores=z["scores"]) for z in rows
            ]
            continue
        strata = dict(all=rows)
        for tag in ("en", "zh"):
            strata[tag] = [r for r in rows if r["language"] == tag]
        if condition == "search":
            for tag in ("latin", "han"):
                strata["script-" + tag] = [r for r in rows if r["script"] == tag]
        elif condition in ("direct", "drawing"):
            for tag in ("fit", "dev"):
                strata[tag] = [r for r in rows if r["previous"] == tag]
            for tag in (True, False):
                strata["reverse" if tag else "forward"] = [r for r in rows if r["reverse"] == tag]
        result[condition] = {k: summary(v) for k, v in strata.items() if v}
    return result


def decide(s):
    def low(condition, token="main", control="spell", part="all"):
        return s[condition][part][token]["versus"][control]["interval"][0]

    gates = dict(
        gain=low("direct", control="ink") > 0,
        typed=low("direct") > -0.05,
        drawing=low("drawing") > -0.05,
        cited=low("direct", "grounded") > -0.05,
        english=low("english", "title") > -0.05,
    )
    for z in ("en", "zh"):
        v = s["direct"][z]["main"]
        gates["majority_" + z] = v["hits"]["varied"] * 2 > v["n"]
        if z in s["search"] and s["search"][z]["title"]["n"] >= 32:
            gates["search_" + z] = low("search", "title", part=z) > -0.05
    return dict(checks=gates, eligible=all(gates.values()))


def grade(q, body, a, obs, lookup, gold, meta, script=None):
    tag = obs["tag"]
    src = ref.intake(a, tag, body)
    assert ref.same_json(obs["source"], ref.capture(src))
    raw = [src.query.folio] + ([src.seen.folio] if src.question else [])
    for raw0, code in zip(raw, obs["streams"], strict=True):
        ref.reopen(a.joint, code, raw0)
    labels = {}
    elapsed = {}
    d = tag["route"].removeprefix("prior-")
    for k, z in obs["results"].items():
        key, reading, doc = ref.consult(a, "ink" if k == "varied" else k, src, z)
        hit = bool(doc and lookup and doc.head == lookup.head)
        mark = dict(title=bool(key == q), entry=hit)
        if d in ref.FULL or d == "browser":
            x = obs["results"][z["reuse"]] if "reuse" in z else z
            output = ref.reply(a, src, doc, x["reply"])
            if gold:
                full = ref.earned(key, doc, output, *gold, a.joint.alphabet.words)
                assert all(full[f] == u for f, u in mark.items())
                mark = {f: bool(full[f]) for f in ref.METRICS}
            else:
                assert d == "browser"
                mark.update(ended=output.stop == "eos")
        labels[k] = mark
        elapsed[k] = dict(
            time=z["time"], write=z.get("seconds", 0.0), reused=z.get("reuse"), read=reading
        )
    return dict(
        i=tag["ordinal"],
        route=tag["route"],
        language=tag["language"],
        group=tag["group"],
        previous=meta.get("previous", meta.get("available")),
        script=script,
        reverse=meta.get("reverse"),
        camera=obs["camera"],
        scores=labels,
        cost=elapsed,
    )


def resolved_targets(manifest, truth):
    # make() shared one list across the two digest arrays. A double
    # reversal cancelled there. The prompts and addressed items use the
    # requested order. Reconcile hashes before the first answer is scored.
    from research.stream_phrase_panel import revised

    orders = []
    qs = {(s["ordinal"], s["route"]): s["sha"] for s in manifest["cases"]}
    for j, (v, x) in enumerate(zip(manifest["illustrated"], truth["control"], strict=True)):
        key = x["key"]
        stages = [k["stage"] for k in key["items"]]
        assert v["target_sha"] == key["targets"] and len(set(key["targets"])) == 2
        assert stages == v["answer_classes"] and len(set(stages)) == 2
        for k, q in revised(j, x["word"], stages, x["english"], x["other"]).items():
            assert qs[j, k] == h(q)
        reverse = bool(j // 2 % 2)
        ordered = v["target_sha"][::-1] if reverse else list(v["target_sha"])
        orders.append(
            dict(
                id=v["id"], requested=stages, original=v["target_sha"], aligned=ordered, reversed=reverse
            )
        )
    assert len(orders) == 128 and sum(s["reversed"] for s in orders) == 64
    return orders


def references(a, j, route, manifest, truth, previous, oldmeta, oldrows, orders):
    name = route.removeprefix("prior-")
    if route.startswith("prior-"):
        row = oldrows[j]
        meta = oldmeta[j]
        key = previous[j]
    else:
        x = truth["control"][j]
        v = manifest["illustrated"][j]
        meta = dict(id=v["id"], group=v["family"], previous=v["previous"], reverse=False)
        row = dict(id=v["id"], head=x["word"], english=x["english"], donor=x["other"])
        key = dict(x["key"], targets=orders[j]["aligned"])
        assert v["id"] == orders[j]["id"]
    word = row[{"last": "donor", "english": "english"}.get(name, "head")]
    page = a.model.shelf.lookup(word)
    assert page.head == word
    target = ref.get_page(a, meta, row, key) if name in ref.FULL else None
    if not route.startswith("prior-"):
        meta["reverse"] = bool(j // 2 % 2)
    return word, page, target, meta, None


@torch.inference_mode()
def main(pin):
    t = time.perf_counter()
    cg = cpu()
    assert not OUT.exists() and not SCORES.exists()
    m, todo = close(pin)
    p = m["settings"]
    manifest = verify(p["panel"])
    assert manifest["key"] == sha(KEY)
    truth = read(KEY)
    orders = resolved_targets(manifest, truth)
    previous = ref.key()
    oldmeta = ref.sealed(manifest["old"])["cases"]
    oldrows = read(ref.ROWS)
    assert sha(ref.RESULT) == ORIGINAL
    prior = {(z["route"], z["i"]): z for z in load_rows(ref.SCORES, read(ref.RESULT)["private"])}
    assert len(prior) == 640
    a, _ = ref.Model.load(ref.DEPLOY, device="cpu", expected=p["control"]["legacy"]["parent"]["card"])
    details = []
    repeat = Counter()
    try:
        for i, (tag, body) in enumerate(todo):
            j = tag["ordinal"]
            name = tag["route"]
            obs = restore_row(i, tag, m["digest"], m["files"][i])
            meta = manifest["cases"][i]
            if name == "search":
                r = truth["real"][j]
                word = r["word"]
                assert (
                    body["sentence"] == r["query"]
                    and r["query"][r["start"] : r["start"] + len(word)] == word
                )
                page = a.model.shelf.lookup(word)
                assert (
                    page.group == tag["group"] == r["group"]
                    and normalized(page.head) == normalized(word)
                    and h(page.text()) == r["entry"]
                )
                row = grade(word, body, a, obs, page, None, meta, r["script"])
            elif name == "browser":
                word = ("山", "水")[j]
                page = a.model.shelf.lookup(word)
                assert bool(page) == meta["available"]
                row = grade(word, body, a, obs, page, None, meta)
            else:
                word, page, gold, metadata, script = references(
                    a, j, name, manifest, truth, previous, oldmeta, oldrows, orders
                )
                row = grade(word, body, a, obs, page, gold, metadata, script)
            details.append(row)
            if name.startswith("prior-"):
                old = prior[(name[6:], j)]
                for k in ARMS[:2]:
                    repeat[k + "/compared"] += 1
                    if old["arms"][k]["scores"] == row["scores"][k]:
                        repeat[k + "/same"] += 1
            if (i + 1) % 100 == 0:
                print(i + 1, round(time.perf_counter() - t, 2), flush=True)
    finally:
        a.close()
    stats = combine(details)
    cost = {
        k: dict(
            titles=sum(r["cost"][k]["time"] for r in details),
            seconds=sum(r["cost"][k]["write"] for r in details),
            reuses=sum(r["cost"][k]["reused"] is not None for r in details),
            reading=Counter(r["cost"][k]["read"] for r in details),
        )
        for k in ARMS
    }
    assert sha(FREEZE) == pin
    decision = decide(stats)
    write(
        OUT,
        dict(
            program=sha(__file__),
            freeze=pin,
            original=ORIGINAL,
            figure_order=orders,
            control=repeat,
            seed=SEED,
            rows=save_rows(SCORES, details),
            results=stats,
            decision=decision,
            time=cost,
            resources=receipt(cg, t),
        ),
    )
    print("graded", sha(OUT), decision, repeat, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
