"""Check the recorded predictions before opening the caption references."""

from collections import Counter, defaultdict
import argparse
from statistics import median
import time

import numpy as np

from radial.stream_caption import cluster, neighbor_box
from radial.stream_plate import Item
from research.stream_caption_pages import labeled, inputs, acquire, read, write, sha, LOCAL, OUT
from research.emit_stream_caption import FREEZE, DECISIONS, OFFICIAL, GUARD, versions, crop_hash, GROUPS
from research.train_stream_caption import PIN, match
from research.review_stream_routing import truth
from research.train_stream_routing import ANNOTATIONS, SOURCE
from research.train_stream_column import references, SUBJECTS, expense

ARMS = ("caption", "form", "shift", "rank")
RESULT = OUT / "result.json"
SCORES = LOCAL / "grades.json"
SEED = 49576


def check(pin):
    if not pin or sha(FREEZE) != pin:
        raise ValueError("Check both test outputs before any grade")
    seal = read(FREEZE)
    meta, expected = versions(seal["fit"])
    if expected != seal["bindings"] or seal["base"] != GUARD or sha(DECISIONS) != seal["decisions"]:
        raise ValueError("A required certificate changed")
    data = read(DECISIONS)
    old = read(OFFICIAL)
    assert tuple(data) == GROUPS
    for part in GROUPS:
        for page, rec, v in zip(inputs(part), data[part], old[part], strict=True):
            assert page["id"] == rec["id"] == v["id"] and page["png"] == rec["png"] == v["png"]
            assert rec["glyphs"] == v["reply"]
            assert v["active"] and not v["vote"]["turns"]
            ids = rec["indices"]
            assert ids == list(cluster([Item(**a) for a in v["items"]]))
            assert len(rec["names"]) == 5 * bool(ids)
            if v["single"]:
                assert v["readings"]["all"] == rec["names"]
            arms = rec["arms"]
            assert set(arms) == set(ARMS)
            assert arms["rank"] == [meta["rank"].get(f"{len(ids)},{j}") for j in range(len(ids))]
            assert arms["shift"] == arms["caption"][1:] + arms["caption"][:1]
            if ids:
                im = acquire(page)
            for k, cap, form in zip(ids, rec["captions"], rec["shapes"], strict=True):
                assert k == cap["index"] == form["index"] and form["box"] == v["items"][k]["box"]
                rect = neighbor_box(*page["size"], form["box"])
                assert cap["box"] == (list(rect) if rect else None)
                assert cap["rgba"] == crop_hash(im, rect)
            for name, key in (("caption", "captions"), ("form", "shapes")):
                assert arms[name] == [a["label"] for a in rec[key]]
                assert all(
                    a["label"] in meta[name]["labels"] and 0 <= a["confidence"] <= 1 for a in rec[key]
                )
    return meta, data, old


def heads(ranks):
    return ranks[0]["spelling"] if ranks else None


def study(part, rows, prev, labels):
    reference = {r["id"]: b for r, b in labeled(part, PIN)}
    if part == "new":
        _, names = truth(SOURCE, ANNOTATIONS)
    else:
        names = dict(zip(reference, references(part, SUBJECTS), strict=True))
    assert list(names) == list(reference)
    cases = []
    status = Counter()
    detailed = defaultdict(Counter)
    extras = []
    for rec, base in zip(rows, prev, strict=True):
        key = rec["id"]
        if key not in reference:
            status["other"] += 1
            status["false"] += bool(rec["indices"])
            status["new_false"] += bool(rec["indices"]) and not base["single"]
            if rec["indices"]:
                extras.append(key)
            continue
        current = heads(rec["names"])
        old = heads(base["readings"]["all"])
        now = bool(current and current in names[key])
        prior = bool(old and old in names[key])
        status.update(
            named=int(bool(current)),
            original=int(prior),
            hit=int(now),
            initial=int(current == names[key][:1]),
            gain=int(now and not prior),
            loss=int(prior and not now),
        )
        boxes = [s["box"] for s in base["items"]]
        records = reference[key]
        all_match = match([b[0] for b in records], boxes)
        assoc = {i: j for i, j, score in all_match}
        root = dict(
            id=key,
            previous=old,
            suggested=current,
            subject=names[key],
            won=now,
            earlier=prior,
            regions=len(boxes),
            associated=len(rec["indices"]),
            matches=len(assoc),
            n=len(records),
        )
        data = {a: [] for a in ARMS}
        for i, (_, s) in enumerate(records):
            j = assoc.get(i)
            info = detailed[s]
            info["n"] += 1
            mapped = j in rec["indices"]
            info["assigned_box"] += int(mapped)
            for a in ARMS:
                predicted = rec["arms"][a][rec["indices"].index(j)] if mapped else None
                info[a] += int(predicted == s)
                info[a + "_incorrect"] += int(bool(predicted) and predicted != s)
                data[a].append(
                    dict(
                        expected=s,
                        predicted=predicted,
                        known=s in labels,
                        right=int(predicted == s),
                        index=j,
                    )
                )
        cases.append(
            dict(
                **root,
                votes=data,
                hits={a: sum(z["right"] for z in data[a]) for a in ARMS},
                assigned={a: sum(bool(s) for s in rec["arms"][a]) for a in ARMS},
                seconds=rec["seconds"],
            )
        )
    assert len(cases) == len(names)
    res = dict(
        pages=len(names),
        subjects=status,
        entries=sum(q["n"] for q in cases),
        boxes=sum(q["regions"] for q in cases),
        matched=sum(q["matches"] for q in cases),
        associated=sum(q["associated"] for q in cases),
        ms_median=1000 * median(q["seconds"] for q in cases),
        captions=detailed,
        unseen=sum(b["n"] for s, b in detailed.items() if s not in labels),
    )
    n = len(cases)
    draw = np.random.default_rng(SEED).integers(n, size=(10000, n))
    comparison = {}
    before = np.array([q["hits"]["caption"] for q in cases])
    for key in ARMS:
        hit = np.array([q["hits"][key] for q in cases])
        emitted = sum(q["assigned"][key] for q in cases)
        success = int(hit.sum())
        agree = sum(q["hits"][key] == q["n"] == q["assigned"][key] for q in cases)
        diff = before - hit
        comparison[key] = dict(
            hit=success,
            given=emitted,
            precision=success / max(1, emitted),
            recall=success / res["entries"],
            exact_pages=agree,
            mean_hit_difference=float(diff.mean()),
            gains=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            limits=np.quantile(diff[draw].mean(1), [0.025, 0.975]).tolist(),
        )
    primary = comparison["caption"]
    res["arms"] = comparison
    res["pass"] = (
        primary["recall"] >= 0.90
        and primary["precision"] >= 0.97
        and comparison["shift"]["limits"][0] > 0
    )
    return res, dict(cases=cases, other_groups=extras)


def main(pin):
    if SCORES.exists() or RESULT.exists():
        raise FileExistsError(RESULT)
    t, c = time.perf_counter(), time.process_time()
    meta, data, old = check(pin)
    ledger = {}
    tables = {}
    for k in GROUPS:
        tables[k], ledger[k] = study(k, data[k], old[k], meta["caption"]["labels"])
        print(k, tables[k]["arms"], tables[k]["subjects"])
    write(SCORES, ledger)
    a = sum((Counter(v["subjects"]) for v in tables.values()), Counter())
    write(
        RESULT,
        dict(
            freeze=pin,
            references=PIN,
            code=sha(__file__),
            tables=tables,
            ledger=sha(SCORES),
            seed=SEED,
            caption=all(v["pass"] for v in tables.values()),
            cluster=a["gain"] > 0 and a["loss"] == 0 and a["new_false"] == 0,
            cost=expense(t, c),
        ),
    )
    print("sealed", sha(RESULT))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pin")
    main(p.parse_args().pin)
