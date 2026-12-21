"""Paired effects for two distinct ways of using a smaller visual reader."""

import math
from collections import Counter
from time import perf_counter
import sys
import numpy as np
from research.visible_subject import audit as full_audit
from research.pictured_catalogue.assess import reference
from research.illustrated_order import prepare as previous
from equisymbol.visual_dialogue import volume, chronology, illustrated_reading as model
from . import audit, study as s
from .study import c

DRAWS = 10_000
ARMS = ("joint", "deferred", "local")
LANG = ("all", "en", "zh")


def grade(answer, ref, target):
    subject = answer["decision"]["name"]
    name = subject == ref["title"]
    reply = answer["reply"]
    illustrated = reply is not None and len(reply["marks"]) > 0
    if illustrated:
        assert answer["status"] == "opened"
    if ref["reverse"]:
        target = target[::-1]
    correct = bool(
        name
        and (
            (illustrated and reply["marks"] == target and reply["stop"] == "stop")
            if ref["present"]
            else (answer["status"] == "missing" and reply is None)
        )
    )
    return dict(
        name=name,
        correct=correct,
        illustrated=illustrated,
        wrong_page=illustrated and not name,
        declined=subject is None,
        computed=answer["general"],
        status=answer["status"],
        direction=answer["direction"]["reverse"],
        seconds=answer.get("seconds"),
    )


def groups(rows):
    batches = []
    for j in sorted({r["pair"] for r in rows}):
        group = [r for r in rows if r["pair"] == j]
        assert (
            len(group) == 8
            and len({(r["present"], r["language"], r["reverse"]) for r in group}) == 8
        )
        batches.append(group)
    return batches


def draw(n, reps=DRAWS):
    return np.random.Generator(np.random.PCG64(s.SEED)).integers(n, size=(reps, n))


def interval(x):
    return list(map(float, np.quantile(x, [0.025, 0.975], method="linear")))


def effects(batches, indices, arm):
    report = {}
    for lang in LANG:
        parts = {}
        for key, present, metric in (
            ("available", True, "correct"),
            ("declines", False, "correct"),
            ("false_illustrations", False, "illustrated"),
            ("present_names", True, "name"),
            ("missing_names", False, "name"),
            ("accuracy", None, "correct"),
            ("perfect", None, "perfect"),
        ):

            def score(batch, which):
                chosen = [
                    r["arms"][which]
                    for r in batch
                    if (present is None or r["present"] == present)
                    and (lang == "all" or r["language"] == lang)
                ]
                return (
                    [int(all(x["correct"] for x in chosen))]
                    if metric == "perfect"
                    else [int(x[metric]) for x in chosen]
                )

            own = np.array([score(b, arm) for b in batches])
            control = np.array([score(b, "joint") for b in batches])
            diff = (own - control).mean(axis=1)
            parts[key] = dict(
                n=int(own.size),
                count=int(own.sum()),
                rate=float(own.mean()),
                joint=int(control.sum()),
                gains=int((own > control).sum()),
                losses=int((own < control).sum()),
                difference=float(diff.mean()),
                interval=interval(diff[indices].mean(axis=1)),
            )
        report[lang] = parts
    return report


def speed(rows, reps=DRAWS):
    timed = [r for r in rows if r["arms"]["joint"]["seconds"] is not None]
    assert len(timed) == s.SAMPLE
    blocks = [
        [r for r in timed if r["pair"] == k] for k in sorted({r["pair"] for r in timed})
    ]
    j = draw(len(blocks), reps)
    summed = np.array(
        [
            [math.fsum(r["arms"][arm]["seconds"] for r in b) for arm in ARMS]
            for b in blocks
        ],
        dtype=float,
    )
    assert summed.min() > 0
    counts = Counter((r["language"], r["present"]) for r in timed)
    terms = summed[j].sum(axis=1)
    rec = dict(
        matched=len(timed),
        pairs=len(blocks),
        partial=sum(len(b) < 8 for b in blocks),
        rows_per_pair={str(k): v for k, v in Counter(map(len, blocks)).items()},
        counts={lang + "-" + str(int(p)): n for (lang, p), n in counts.items()},
        n_subjects=len({(r["pair"], r["present"]) for r in timed}),
        joint_first=sum(r["index"] % 2 == 0 for r in timed),
        calls_saved=sum(not r["arms"]["deferred"]["computed"] for r in timed),
    )
    for k, arm in enumerate(ARMS):
        v = [r["arms"][arm]["seconds"] for r in timed]
        ratio = summed[:, 0].sum() / summed[:, k].sum()
        ci = interval(terms[:, 0] / terms[:, k])
        rec[arm] = dict(
            seconds=sum(v),
            median=float(np.median(v)),
            p95=float(np.quantile(v, 0.95)),
            ratio=float(ratio),
            interval=ci,
            speedup=ci[0] > 1,
            full_seconds=None
            if arm == "joint"
            else math.fsum(x["arms"][arm]["seconds"] for x in rows),
        )
    return rec


def decision(performance, timing, checks, params):
    small = performance["local"]["all"]
    p = checks["deferred"]
    local = dict(
        coverage=small["available"]["rate"] >= 0.75,
        declines=small["declines"]["rate"] >= 0.75,
        spurious=small["false_illustrations"]["rate"] <= 0.05,
        same_available=small["available"]["interval"][0] > -0.02,
        same_declines=small["declines"]["interval"][0] > -0.02,
        reduction=params["local"] * 100 < params["joint"],
    )
    identical = (
        p["identical_visible"] == p["calls"]
        and checks["joint"]["identical_visible"] == p["matched_visible"] == s.SAMPLE
    )
    return dict(
        checks=local,
        local_replacement=all(local.values()),
        local_faster=timing["local"]["speedup"],
        deferred_faster=timing["deferred"]["speedup"],
        deferred_equivalent=identical and p["language_calls"] < p["calls"],
    )


def prior_log():
    transfer = c.read(chronology.INDEX, chronology.CAPTIONS)
    trained = c.read(previous.TRAINING, transfer["training"])
    return list(c.consume(previous.LOG, trained["files"]["ledger"]))


def inputs(pin, verdict):
    verification, b = s.load("verified", pin)
    a, d, pins = audit.ledger(verification["local"], verification["deferred"])
    terminal, other = s.original.load("recount", verdict)
    report, _ = s.original.load("result", terminal["result"])
    assert report["verification"] == verification["verification"] == a["verification"]
    assert all(v == other[k] for k, v in pins.items() if k in other)
    _, release, _, source, q, _, _ = s.inputs(a["verification"])
    historical, _, _ = full_audit.files(release)
    original = c.consume(historical, release["files"][historical.name])
    cpu, _ = s.records("local", a)
    gpu, _ = s.records("deferred", d)
    refpath = s.original.FRAMES / "references.jsonl.gz"
    refs = {r["id"]: r for r in c.consume(refpath, source["files"][refpath.name])}
    assert len(q) == len(refs)
    return verification, a, d, b | other, q, original, cpu, gpu, refs


def pairs(source, control, cpu, gpu, refs):
    train = prior_log()
    assert len(train) == previous.TRAIN
    pixels = {x["question"] for x in train}
    text = {x["printed"] for x in train}
    families = {x["family"] for x in train}
    covers = {}
    rows = []
    with volume.library() as book:
        for i, (case, full, x, y) in enumerate(
            zip(source, control, cpu, gpu, strict=True)
        ):
            key = case["id"]
            truth = refs[key]
            assert x["id"] == y["id"] == full["id"] == key
            if truth["present"] and truth["title"] not in covers:
                covers[truth["title"]] = reference(truth, book)
            target = covers.get(truth["title"], [])
            assert bool(target) == truth["present"]
            joint = s.original_action(full)
            joint.update(seconds=y["arms"].get("joint", {}).get("seconds"))
            results = {
                "joint": joint,
                "local": x["arms"]["local"],
                "deferred": y["arms"]["deferred"],
            }
            graded = {k: grade(out, truth, target) for k, out in results.items()}
            rows.append(
                dict(
                    index=i,
                    id=key,
                    pair=truth["ordinal"],
                    language=truth["language"],
                    present=truth["present"],
                    reverse=truth["reverse"],
                    serif=truth["serif"],
                    form=truth["form"],
                    known_pixels=case["rgb"] in pixels,
                    known_words=c.digest(truth["wording"]) in text,
                    family_seen=truth["family"] in families
                    if truth["present"]
                    else None,
                    arms=graded,
                )
            )
    return rows


def main(pin, verdict):
    start = s.begin("result")
    verified, a, d, bound, *views = inputs(pin, verdict)
    more = c.pins(
        [
            s.R / "assess.py",
            "research/pictured_catalogue/assess.py",
            "research/illustrated_order/prepare.py",
            previous.TRAINING,
        ]
    )
    rows = pairs(*views)
    batches = groups(rows)
    ix = draw(len(batches))
    perf = {key: effects(batches, ix, key) for key in ARMS}
    timing = speed(rows)
    params = {"local": a["model"]["parameters"], "joint": d["model"]["parameters"]}
    models = dict(
        params=params,
        reduction=params["joint"] / params["local"],
        parameter_saving=1 - params["local"] / params["joint"],
        common_prior=a["assets"]["optical_prior"],
        with_prior=(params["joint"] + a["assets"]["optical_prior"])
        / (params["local"] + a["assets"]["optical_prior"]),
        inventory_ratio=d["assets"]["total"] / a["assets"]["total"],
    )
    check = decision(perf, timing, verified["checks"], params)
    total = Counter(x["present"] for x in rows)
    assert total[True] == total[False] == len(rows) // 2
    overlap = dict(
        matched_image=sum(x["known_pixels"] for x in rows),
        matched_words=sum(x["known_words"] for x in rows),
        old_subject_family=sum(x["family_seen"] for x in rows if x["present"]),
        present=total[True],
    )
    ledger = c.rows(s.HOME / "compared.jsonl.gz", rows)
    s.publish(
        "result",
        start,
        bound | more,
        verified=pin,
        verdict=verdict,
        pairs=len(batches),
        total=len(rows),
        ledger=ledger,
        checks=verified["checks"],
        timing=timing,
        performance=perf,
        models=models,
        decision=check,
        overlap=overlap,
        draws=DRAWS,
        seed=s.SEED,
        evaluated_s=perf_counter() - start[0],
        modes=list(model.TASKS),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
