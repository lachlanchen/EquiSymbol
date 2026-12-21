"""Evaluate feedback only after verifying both issued replies and direct lookups."""

from collections import defaultdict
import math
import sys
from zipfile import ZipFile
import numpy as np
from equisymbol.visual_dialogue import reading, glyph_query as g
from research.printed_address import result as old, source as photos
from . import seal, emit, named, source, study as s
from .study import c, prior

COMPARE = ("distribution", "absolute", "patch")
ALL = s.ARMS + COMPARE
SET = ("all", "narrow", "short", "taller", "seen", "new")
DRAWS = 10000
LEDGER = "graded.jsonl.gz"


def access(pin, proof):
    closed, b = s.read("named", proof)
    if (
        closed["seal"] != pin
        or closed["sources"] != 1584
        or set(closed["files"]) != {named.LABELS, named.CROPS}
    ):
        raise ValueError("Unsealed direct search")
    for path, h in closed["files"].items():
        c.check(s.W / path, h)
    more, entry, refs, answers = named.access(pin)
    assert more.items() <= b.items()
    archive = prior.read("recount", entry["recount"])
    signal = prior.read("result", archive["result"])
    credits = list(c.consume(prior.W / old.LEDGER, signal["ledger"]))
    direct = list(c.consume(s.W / named.LABELS, closed["files"][named.LABELS]))
    return closed, b, entry, refs, answers, credits, direct


def check_named(pic, rec, ref, fd, find, z, seen):
    for k in s.VIEWS:
        if rec["queries"][k]["code"] is not None:
            seal.from_bytes(fd, rec["queries"][k]["code"])
    codes = seal.from_bytes(fd, rec["index"], len(rec["boxes"]))
    raster = g.marks(reading.spelled(ref["name"]))
    assert c.digest(raster.tobytes()) == find["query"]
    cue = np.frombuffer(bytes.fromhex(find["code"]), "<f4").astype(float)
    assert cue.shape == codes.shape[1:] and abs(float(np.linalg.norm(cue)) - 1) < 2.0e-5
    vals = 16.0 * np.einsum("ij,j->i", codes, cue) + 1.5 * np.log(
        np.maximum(rec["confidence"], 1.0e-8)
    )
    ix = find["choice"]
    if (
        ix != int(vals.argmax())
        or abs(vals[ix] - find["score"]) > 1e-10
        or not math.isfinite(find["score"])
    ):
        raise ValueError("Direct search score")
    assert rec["boxes"][ix] == find["box"]
    raw = z.read(find["packet"] + ".eqg")
    assert c.digest(raw) == find["packet"] and find["ns"] > 0
    arm = reading.opaque(raw).cells
    assert len(arm) == 1 and arm[0].digest == find["glyph"]
    np.testing.assert_array_equal(
        arm[0].pixels(), np.asarray(pic.crop(tuple(find["box"])).convert("RGBA"))
    )
    seen.add(find["packet"])


def accuracy(rec, ref, answer, credit, find, names):
    assert all(
        ref[k] == rec[k] == find[k] == answer[k] for k in ("ordinal", "id", "rgb")
    )
    assert credit["image"] == ref["rgb"] and credit["ordinal"] == ref["ordinal"]
    best = max(old.evaluate(dict(box=b), ref, False)["iou"] for b in rec["boxes"])
    hit = best >= 0.5
    old_name = ref["name"] in names
    narrow = ref["narrow"]
    short = (ref["box"][3] - ref["box"][1]) * ref["grid"][0] < ref["size"][1]
    assert credit["below_one_row"] == short and credit["narrow"] == narrow
    turns = {}
    times = dict(index=rec["index_ns"], named=find["ns"])
    for v in s.VIEWS:
        record = answer["views"][v]["record"]
        text = record["text"] or ""
        exact = record["stop"] in c.STOP and photos.text(text) == ref["name"]
        correct = credit["views"][v]
        assert bool(exact) == correct["exact"]
        arms = {}
        for k in ALL:
            out = (
                old.evaluate(rec["views"][v]["arms"][k], ref, exact)
                if k in s.ARMS
                else correct["spatial"][k]
            )
            arms[k] = {m: out[m] for m in ("iou", "hit", "joint")}
        assert not any(arms[k]["hit"] for k in s.ARMS) or hit
        turns[v] = dict(
            exact=exact,
            blank=rec["queries"][v]["code"] is None,
            finished=correct["finished"],
            arms=arms,
        )
        times[v + "_query"] = rec["queries"][v]["query_ns"]
        times[v + "_rank"] = rec["views"][v]["rank_ns"]
    named = old.evaluate(find, ref, False)
    return dict(
        ordinal=ref["ordinal"],
        image=ref["rgb"],
        narrow=narrow,
        short=short,
        taller=not short,
        seen=old_name,
        new=not old_name,
        views=turns,
        ns=times,
        proposals=len(rec["boxes"]),
        offered=hit,
        highest=best,
        named=dict(iou=named["iou"], hit=named["hit"]),
    )


def tally(items):
    def count(col):
        return sum(map(int, col))

    def mean(col):
        return math.fsum(col) / len(items)

    views = {}
    for view in s.VIEWS:
        data = [d["views"][view] for d in items]
        correct = count(row["exact"] for row in data)
        available = count(
            row["exact"] and item["offered"]
            for item, row in zip(items, data, strict=True)
        )
        metrics = {}
        for key in ALL:
            scores = [row["arms"][key] for row in data]
            n = count(v["hit"] for v in scores)
            same = count(v["joint"] for v in scores)
            metrics[key] = dict(
                found=n,
                joint=same,
                wrong_spelling=n - same,
                correct_spelling_miss=correct - same,
                iou=mean(v["iou"] for v in scores),
            )
        views[view] = dict(
            exact=correct,
            eligible_joint=available,
            arms=metrics,
            blank=count(t["blank"] for t in data),
            finished=count(t["finished"] for t in data),
        )
    return dict(
        views=views,
        rows=len(items),
        photos=len(set(v["image"] for v in items)),
        offered=count(r["offered"] for r in items),
        max_iou=mean(r["highest"] for r in items),
        proposals=count(v["proposals"] for v in items),
        named_hit=count(v["named"]["hit"] for v in items),
        named_iou=mean(v["named"]["iou"] for v in items),
    )


def transitions(row):
    a = row["views"]["intact"]["arms"]
    switched = row["views"]["exchanged"]["arms"]

    def delta(k, field):
        return float(a["combined"][field]) - float(a[k][field])

    out = {
        f"vs_{k}_{f}": delta(k, f)
        for k in ALL
        if k != "combined"
        for f in ("hit", "joint", "iou")
    }
    out["named_vs_image"] = float(row["named"]["hit"]) - float(a["image"]["hit"])
    for k in ALL:
        for f in ("hit", "joint"):
            out[k + "_vs_exchange_" + f] = float(a[k][f]) - float(switched[k][f])
    return out


def intervals(ids, records, draws=DRAWS):
    keys = list(records[0])
    by = defaultdict(list)
    for i, t in enumerate(ids):
        by[t].append(i)
    n = len(by)
    arr = np.array([[r[k] for k in keys] for r in records], float)
    count = np.array(list(map(len, by.values())))
    values = np.array([arr[js].sum(0) for js in by.values()])
    rng = np.random.default_rng(s.SEED)
    reps = []
    for lo in range(0, draws, 96):
        choice = rng.integers(n, size=(min(draws - lo, 96), n))
        reps.append(values[choice].sum(1) / count[choice].sum(1)[:, None])
    low, high = np.quantile(np.vstack(reps), [0.025, 0.975], axis=0)
    return {
        k: dict(
            mean=float(arr[:, j].mean()),
            low=float(low[j]),
            high=float(high[j]),
            wins=int((arr[:, j] > 0).sum()),
            losses=int((arr[:, j] < 0).sum()),
        )
        for j, k in enumerate(keys)
    }


def pairs(refs, answers, replies, queries):
    def item(i, k):
        if k == "named":
            return queries[i]
        if k in s.ARMS:
            return replies[i]["views"]["intact"]["arms"][k]
        return answers[i]["views"]["intact"]["maps"][k]

    keys = (*ALL, "named")
    count = photos.pairs(refs)
    summary = {}
    for k in keys:
        own, exchanged = 0, 0
        for i, j in count:

            def both(first, second):
                return (
                    old.evaluate(item(i, k), refs[first], False)["hit"]
                    and old.evaluate(item(j, k), refs[second], False)["hit"]
                )

            own += both(i, j)
            exchanged += both(j, i)
        summary[k] = dict(own=own, reversed=exchanged)
    return dict(n=len(count), choices=summary)


def decisions(comp, paired):
    def pass_all(*keys):
        return all(comp[name]["low"] > 0.0 for name in keys)

    contrast = pass_all(
        *(f"vs_{k}_{f}" for k in ("map", "transferred") for f in ("hit", "joint"))
    )
    ground = pass_all("vs_distribution_hit", "vs_distribution_joint", "vs_image_hit")
    direct = paired["choices"]["named"]
    return dict(
        mechanism=contrast,
        application=ground,
        both=contrast and ground,
        uses_map=pass_all("vs_reply_hit"),
        named=pass_all("named_vs_image") and direct["own"] > direct["reversed"],
        above_absolute=pass_all("vs_absolute_hit", "vs_absolute_joint"),
    )


def main(pin, proof):
    t = s.begin("result")
    scope, b, frozen, refs, answers, credits, direct = access(pin, proof)
    b.update(s.bind(s.R / "result.py"))
    fit, _ = s.read("detector", frozen["detector"])
    data, _ = source.read(fit["source"], [source.KEYS])
    names = {r["text"] for r in c.consume(source.KEYS, data["files"][source.KEYS.name])}
    assert len(names) == data["roster"]["types"]
    replies = list(seal.records(frozen))
    scores = []
    seen = set()
    with ZipFile(s.W / named.CROPS) as z, ZipFile(photos.IMAGES) as pics, (
        s.W / emit.CODE
    ).open("rb") as fd:
        for i, (rec, ref, item, row, find) in enumerate(
            zip(replies, refs, answers, credits, direct, strict=True)
        ):
            assert i == rec["ordinal"]
            check_named(photos.member(pics, ref), rec, ref, fd, find, z, seen)
            scores.append(accuracy(rec, ref, item, row, find, names))
        assert (
            fd.read(1) == b""
            and len(seen) == scope["packets"]
            and sorted(z.namelist()) == sorted(k + ".eqg" for k in seen)
        )
    groups = {}
    for k in SET:
        sub = [r for r in scores if k == "all" or r[k]]
        groups[k] = tally(sub) if sub else dict(rows=0)
    comp = intervals([r["image"] for r in scores], [transitions(d) for d in scores])
    linked = pairs(refs, answers, replies, direct)
    assert linked["n"] == 159
    assert groups["short"]["rows"] == 608 and groups["narrow"]["rows"] == 1159
    assert groups["all"]["views"]["intact"]["arms"]["distribution"]["found"] == 935
    assert groups["all"]["views"]["intact"]["arms"]["distribution"]["joint"] == 840
    elapsed = {}
    for k in scores[0]["ns"]:
        vals = np.array([r["ns"][k] for r in scores])
        elapsed[k] = dict(total_ns=int(vals.sum()), median_ns=float(np.median(vals)))
    marks = c.rows(s.W / LEDGER, scores)
    result = decisions(comp, linked)
    s.publish(
        "result",
        t,
        b,
        seal=pin,
        named=proof,
        groups=groups,
        pairs=linked,
        seed=s.SEED,
        draws=DRAWS,
        elapsed=elapsed,
        comparisons=comp,
        decision=result,
        ledger=marks,
    )
    print(result, groups["all"]["views"]["intact"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
