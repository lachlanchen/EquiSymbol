"""Only complete optical ledgers can be joined to the held Hán-Nôm annotations."""

from __future__ import annotations

from collections import Counter, defaultdict
import sys
import time
import numpy as np

from research import emit_stream_nom_reader as emit
from research import build_stream_nom_reader as fit
from research.build_stream_nom_reader import corpus, overlap, PRIOR, normalized, Levenshtein
from research.stream_legend import sha, write
from research.stream_exam_kit import save_rows
from research.emit_stream_inline import cpu, receipt


RESULT = fit.PUB / "result.json"
LEDGER = fit.PRIVATE / "evaluation.jsonl.gz"
SEED = 848117
SELECTIVE = "selective"
BOOT = 10000


def cohort(pin):
    meta, observed, book = emit.authenticate(pin)
    spec = corpus.certify(fit.INVENTORY)
    test = []
    familiar = set()
    for m, p in zip(spec["assignment"], corpus.rows(["chars"]), strict=True):
        if m["row"] != m["original"]:
            continue
        raw = p["chars"]
        if m["split"] == "train":
            familiar.update(z["text"] for z in raw if z["text"] and len(z["text"]) == 1)
        if m["split"] == "test":
            r = observed[len(test)]
            assert r["id"] == m["row"] and r["source"] == m["source"]
            assert all(a["offset"] < b["offset"] for a, b in zip(raw, raw[1:]))
            test.append((r, raw))
    assert len(test) == emit.M
    return meta, test, familiar, book


def memberships(token, seen, prior, current, item):
    if len(token) != 1:
        return ("all", "non_scalar")
    flags = [
        "all",
        "high" if ord(token) > 65535 else "bmp",
        "in_prior" if token in prior else "not_in_prior",
        "seen" if token in seen else "no_training_example",
        "available" if token in current else "unavailable",
    ]
    if item["uncertain"]:
        flags.append("uncertain")
    if ord(token) > 65535:
        if token in current:
            flags.append("high_available")
        if token not in seen:
            flags.append("high_novel")
    return flags


def measure(y, estimate, offered, pairs, sections):
    if len(estimate) != len(offered):
        raise ValueError("length mismatch")
    out = normalized("".join(c if b else "\ufffc" for c, b in zip(estimate, offered, strict=True)))
    goal = normalized("".join(y))
    result = Counter(
        pages=1,
        reference=len(goal),
        emitted=len(estimate),
        assigned=sum(offered),
        edit=Levenshtein.distance(goal, out),
        same=int(goal == out),
    )
    for i, (c, roles) in enumerate(zip(y, sections, strict=True)):
        j = pairs.get(i)
        aligned = j is not None
        labeled = aligned and offered[j]
        equal = labeled and c == estimate[j]
        for key in roles:
            result[key] += 1
            result[key + "_ordered"] += int(aligned)
            result[key + "_named"] += int(labeled)
            result[key + "_right"] += int(equal)
    result["false"] = int(result["assigned"] - result["all_right"])
    return result


def admit(s):
    z = s["forced"]
    t = s["masked"]
    optional = dict(
        pixels=s["verified"] and z["high"] == 4822 and z["high_ordered"] == 4808,
        recovers=z["high_right"] >= z["high"] / 4,
        edits=s["change"] > 0,
        groups=s["improved"] >= 3,
    )
    auto = dict(
        supplementary=t["high_named"] > 0 and t["high_right"] * 10 >= t["high_named"] * 9,
        retained=t["high_right"] * 2 >= z["high_right"],
        all=t["assigned"] > 0 and t["all_right"] * 10 >= t["assigned"] * 9,
    )
    publish = all(optional.values())
    return dict(display=optional, conditions=auto, offer=publish, name=publish and all(auto.values()))


def summary(rows, winner):
    order = (*emit.ACTIVE, SELECTIVE)
    grouped = defaultdict(lambda: defaultdict(Counter))
    totals = defaultdict(Counter)
    for row in rows:
        for k in order:
            grouped[row["group"]][k].update(row["counts"][k])
            totals[k].update(row["counts"][k])
    assert len(grouped) == 4
    means = {}
    bands = {}
    names = sorted(grouped)
    ratios = {
        name: np.array([grouped[q][name]["edit"] / grouped[q][name]["reference"] for q in names])
        for name in order
    }
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = rng.integers(0, len(names), size=(BOOT, len(names)))
    for k, value in ratios.items():
        means[k] = dict(mean=value.mean().item(), by_group=value.tolist())
        gain = ratios["archived"] - value
        bands[k] = dict(
            saved=gain.mean().item(),
            improved=int((gain > 0).sum()),
            bounds=np.percentile(gain[draws].mean(axis=1), [2.5, 97.5]).tolist(),
        )
    assert (
        totals["archived"]["high_right"] == 0
        and totals["archived"]["all"] == 22032
        and totals["archived"]["all_ordered"] == 21912
    )
    assert totals[winner]["high"] == 4822 and totals[winner]["high_ordered"] == 4808
    decision = admit(
        dict(
            verified=True,
            forced=totals[winner],
            masked=totals[SELECTIVE],
            change=bands[winner]["saved"],
            improved=bands[winner]["improved"],
        )
    )
    evidence = {
        g: {
            k: {
                h: grouped[g][k][h]
                for h in (
                    "pages",
                    "reference",
                    "edit",
                    "assigned",
                    "all_right",
                    "high",
                    "high_named",
                    "high_right",
                )
            }
            for k in order
        }
        for g in names
    }
    return dict(
        decision=decision, groups=names, totals=totals, by_book=evidence, edits=means, paired=bands
    )


def main(pin):
    start = time.perf_counter()
    cg = cpu()
    if RESULT.exists() or LEDGER.exists():
        raise FileExistsError("immutable evaluation")
    spec, test, familiar, book = cohort(pin)
    winner = spec["arm"]
    y = []
    prior = set(book[:PRIOR])
    levels = {name: set(book[: engine["size"]]) for name, engine in spec["studies"].items()}
    levels.update(archived=prior, selective=levels[winner])
    differences = Counter()
    for row, chars in test:
        matches = overlap.measure(overlap.xyxy([g["bbox_px"] for g in chars]), row["rect"])
        raw = [i["text"] or "" for i in chars]
        allm = {}
        for name in (*emit.ACTIVE, SELECTIVE):
            d = row["arms"][winner if name == SELECTIVE else name]
            assigned = d["mask"] if name == SELECTIVE else [True] * len(row["rect"])
            groups = [
                memberships(c, familiar, prior, levels[name], v) for c, v in zip(raw, chars, strict=True)
            ]
            allm[name] = measure(raw, d["text"], assigned, dict(matches["chain"]), groups)
        for a, b in [("archived", "prior"), (winner, "float"), (winner, "shuffled")]:
            edits = sum(
                x != z for x, z in zip(row["arms"][a]["text"], row["arms"][b]["text"], strict=True)
            )
            differences[a + "-" + b] += edits
        y.append(
            dict(
                id=row["id"],
                group=row["group"],
                source=row["source"],
                matches=matches["chain"],
                counts=allm,
            )
        )
    stats = summary(y, winner)
    write(
        RESULT,
        dict(
            freeze=pin,
            selection=spec["choice"],
            producer=sha(__file__),
            ledger=save_rows(LEDGER, y),
            arm=winner,
            changes=differences,
            observations=len(y),
            train_labels=len(familiar),
            draws=BOOT,
            seed=SEED,
            **stats,
            cost=receipt(cg, start),
        ),
    )
    print(sha(RESULT), winner, stats["decision"], flush=True)
    for arm, a in stats["totals"].items():
        print(
            arm,
            [
                a[h]
                for h in ("assigned", "all_right", "high_right", "high_named", "high_available", "edit")
            ],
            stats["edits"][arm]["mean"],
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
