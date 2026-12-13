"""How often does a relative confidence substitute ink when the answer isn't present?"""

from __future__ import annotations
from hashlib import sha256
import sys
from time import perf_counter
import math

import numpy as np

from radial.stream_open_sign import SCALE, Dictionary
from research.grade_stream_open_sign import query_labels, TEST
from research import emit_stream_open_sign as release
from research.stream_open_sign_data import OUT, LOCAL, read, write, sha
from research.emit_stream_inline import cpu, receipt

PUBLIC = OUT / "absence"
PRIVATE = LOCAL / "absence"
PLAN = PUBLIC / "design.md"
CAL = PUBLIC / "fit.json"
RESULT = PUBLIC / "result.json"
PATHS = (
    "radial/stream_absent_sign.py",
    "radial/stream_open_sign.py",
    "research/grade_stream_absent_sign.py",
    "research/grade_stream_open_sign.py",
    "radial/stream_example_bank.py",
)
METHODS = ("fixed", "relative", "absolute", "keep")
SEED = 962102
FIT = "ordinary"


def groups(bank, part):
    assert part in ("dev", "test")
    order = release.groups(bank["novel"])
    ids = sorted(range(len(order)), key=lambda i: sha256(f"absence/962101/{i}".encode()).digest())
    return [order[j] for j in ids[int(part == "test") :: 2]]


def data(part, choice, seal):
    assert sha(release.FIRST) == choice and __debug__
    model = read(release.FIRST)
    assert model["chosen"] == FIT and model["implementation"] == sha(
        "research/grade_stream_open_sign.py"
    )
    proof = release.evidence("initial", model["states"])
    assert proof["fits"] == model["fits"]
    assert (FIT + "-dictionary.npz") in proof["files"]
    if part == "test":
        assert sha(TEST) == seal
        scored = read(TEST)
        assert scored["decision"] == choice
        proof = release.evidence("test", scored["states"])
    else:
        assert sha(PLAN) == seal
    assert (FIT + "-" + part + ".npz") in proof["files"]
    bank = dict(np.load(release.BASE))
    keys = query_labels(part, bank)
    ids = groups(bank, part)
    label = keys["label"]
    coord = {i: j for j, g in enumerate(ids) for i in g}
    rows = np.flatnonzero(np.isin(label, list(coord)))
    n = dict(
        queries=len(rows),
        labels=len(set(label[rows])),
        active=len({coord[k] for k in label[rows]}),
        banks=len(ids),
        slots=len(coord),
        sizes=sorted({len(g) for g in ids}),
    )
    z = np.load(LOCAL / (FIT + "-" + part + ".npz"))["z"]
    assert len(z) == len(label) and keys["novel"][rows].all()
    assert n["queries"] >= 300 and n["labels"] >= 100 and n["active"] >= 16
    assert not set(coord).intersection(np.concatenate(groups(bank, "dev" if part == "test" else "test")))
    return n, rows, label, ids, coord, z, model["measurements"][FIT]["local"]["threshold"]


def records(rows, label, ids, coord, z, *, shots=5, width=None, probe="both"):
    digits = np.load(LOCAL / (FIT + "-dictionary.npz"))["packed" + str(shots)]
    encoded = {g: Dictionary(digits[v].tobytes()) for g, v in enumerate(ids)}
    out = []
    for q in rows:
        idx = int(q)
        target = int(label[idx])
        source = coord.get(target)

        def record(key, kind):
            options = ids[key]
            if width:
                start = (np.flatnonzero(options == target)[0] - q % width) if kind == "own" else q
                options = options[(start + np.arange(width)) % len(options)]
                table = Dictionary(digits[options].tobytes())
            else:
                table = encoded[key]
            score = table.read(z[idx], 0.0)
            present = kind == "own"
            assert present == (target in options)
            rank = None
            if present:
                from radial.stream_open_sign import unit

                estimates = table.centers @ unit(z[idx])
                order = np.argsort(-estimates, kind="stable")
                assert score.slot == order[0]
                rank = int(np.flatnonzero(options[order] == target)[0] + 1)
            return dict(
                rank=rank,
                row=idx,
                group=source if source is not None else key,
                role=kind,
                library=key,
                count=len(options),
                target=target,
                best=int(options[score.slot]),
                slot=score.slot,
                similarity=score.cosine,
                relative=score.probability,
                second=score.next_cosine,
            )

        if probe == "missing":
            assert target < 0
            out.append(record(idx % len(ids), "missing"))
        elif probe == "hard":
            out.append(
                max(
                    (record(d, "hard") for d in range(len(ids)) if d != source),
                    key=lambda x: x["similarity"],
                )
            )
        else:
            out.extend([record(source, "own"), record((source + 1) % len(ids), "next")])
    return out


def arrays(block):
    return {k: np.array([r[k] for r in block]) for k in block[0]}


def fit_offset(a):
    missing = int((a["role"] != "own").sum())
    assert len(a["row"]) == missing * 2
    lo, hi = -2.0, 2.0
    for _ in range(64):
        b = (lo + hi) / 2
        u = a["count"] * a["relative"] * np.exp(SCALE * (b - a["similarity"]))
        if (u / (1 + u)).sum() < missing:
            lo = b
        else:
            hi = b
    return (lo + hi) / 2


def scores(a, b):
    # Use scalar libm here and on the client, including complete ties at the operating point.
    keep = np.fromiter(
        (
            1 / (1 / rel + int(n) * math.exp(SCALE * (b - s)))
            for s, rel, n in zip(a["similarity"], a["relative"], a["count"], strict=True)
        ),
        np.float64,
    )
    return dict(fixed=a["relative"], relative=a["relative"], absolute=a["similarity"], keep=keep)


def choose(a, qualities):
    correct = a["best"] == a["target"]
    absent = a["role"] != "own"
    live = np.flatnonzero(a["similarity"] > a["second"])
    if not len(live):
        return None
    order = live[np.argsort(-qualities[live], kind="stable")]
    n = np.arange(1, len(order) + 1)
    tp = correct[order].cumsum()
    fp = absent[order].cumsum()
    ok = (
        (tp * 100 >= n * 92)
        & (fp * 100 <= absent.sum() * 4)
        & np.r_[np.diff(qualities[order]) != 0, True]
    )
    where = np.flatnonzero(ok)
    if not len(where):
        return None
    index = max(where, key=lambda i: (tp[i], tp[i] - n[i], qualities[order[i]]))
    return float(qualities[order[index]])


def summarize(a, mask):
    present = a["role"] == "own"
    n = int(present.sum())
    m = int((~present).sum())
    k = int((mask & present).sum())
    hit = int((mask & (a["target"] == a["best"])).sum())
    wrong = int((mask & ~present).sum())
    total = k + wrong
    return dict(
        present=n,
        absent=m,
        accepted=total,
        declined=len(mask) - total,
        correct=hit,
        mistaken=k - hit,
        false=wrong,
        retained_when_absent=m - wrong,
        precision=hit / total if total else None,
        substituted_when_absent=wrong / m if m else None,
        correct_rate=hit / n if n else None,
        precision_low_prevalence=hit * m / (k * m + 9 * wrong * n) if k * m + 9 * wrong * n else None,
    )


def assess(block, b, cuts):
    a = arrays(block)
    report = {}
    accepted = {}
    unique = a["similarity"] > a["second"]
    for m, score in scores(a, b).items():
        cutoff = cuts[m]
        mask = unique & (score >= cutoff) if cutoff is not None else np.zeros(len(score), bool)
        accepted[m] = mask
        report[m] = summarize(a, mask)
    return (
        dict(
            methods=report,
            rows=len(block),
            first_five=sum(r["rank"] is not None and r["rank"] <= 5 for r in block),
            nearest=sum(r["best"] == r["target"] for r in block),
            ties=int((~unique).sum()),
        ),
        a,
        accepted,
    )


def contrast(a, accept):
    present = a["role"] == "own"
    ok = a["best"] == a["target"]
    assert present.sum() * 2 == len(ok)
    groups, inverse = np.unique(a["group"], return_inverse=True)
    score = []
    for m in METHODS:
        score.extend([accept[m] & ok, accept[m] & ~present])
    counts = np.zeros((len(groups), 1 + len(score)), np.int64)
    np.add.at(counts, inverse, np.column_stack([present] + score).astype(np.int64))
    n = len(groups)
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(n, size=(10000, n))
    sums = counts[draws].sum(axis=1)
    bases = counts.sum(axis=0)
    out = {}
    for i, m in enumerate(METHODS[:-1]):
        detail = {}
        for j, k in enumerate(("correct", "false")):
            candidate = 7 + j
            control = 1 + i * 2 + j
            rates = (sums[:, candidate] - sums[:, control]) / sums[:, 0]
            delta = int(bases[candidate] - bases[control])
            detail[k] = dict(
                net=delta, gain=delta / int(bases[0]), limits=np.percentile(rates, [2.5, 97.5]).tolist()
            )
        out[m] = detail
    return out


def flags(summary, comparisons):
    main = summary["methods"]["keep"]
    basic = (
        (main["precision"] or 0) >= 0.9
        and main["substituted_when_absent"] <= 0.05
        and main["correct_rate"] >= 0.40
    )
    return {
        key: bool(basic and c["correct"]["limits"][0] > 0 and c["false"]["gain"] <= 0.01)
        for key, c in comparisons.items()
    }


def identity():
    return {k: sha(k) for k in PATHS} | {"protocol": sha(PLAN)}


def run(part, choice, seal, *pins):
    start = perf_counter()
    cg = cpu()
    if not __debug__ or part not in ("dev", "test"):
        raise ValueError(part)
    target = CAL if part == "dev" else RESULT
    ledger = PRIVATE / (part + ".json")
    if target.exists() or ledger.exists():
        raise FileExistsError(target)
    model = dict(choice=choice, bindings=identity(), part=part)
    if part == "test":
        if (sha(CAL),) != pins:
            raise ValueError("Calibration must be frozen")
        decision = read(CAL)
        assert decision["bindings"] == model["bindings"] and decision["choice"] == choice
        model.update(calibration=sha(CAL), previous=seal, seed=SEED)
    n, rows, label, ids, coord, z, threshold = data(part, choice, seal)
    primary = records(rows, label, ids, coord, z)
    if part == "dev":
        a = arrays(primary)
        b = fit_offset(a)
        cuts = {m: threshold if m == "fixed" else choose(a, v) for m, v in scores(a, b).items()}
    else:
        b = decision["offset"]
        cuts = decision["cutoffs"]
        assert cuts["fixed"] == threshold
    main, values, accepted = assess(primary, b, cuts)
    model.update(selection=n, offset=b, cutoffs=cuts, main=main)
    material = {"main": primary}
    if part == "test":
        effects = contrast(values, accepted)
        tests = {"one": dict(shots=1), "hard": dict(probe="hard"), "missing": dict(probe="missing")}
        tests.update({str(width): dict(width=width) for width in (2, 4, 8, 16)})
        secondary = {}
        for name, kw in tests.items():
            indices = np.flatnonzero(label < 0) if name == "missing" else rows
            more = records(indices, label, ids, coord, z, **kw)
            secondary[name] = assess(more, b, cuts)[0]
            material[name] = more
        model.update(secondary=secondary, effects=effects, qualified=flags(main, effects))
    ledger.parent.mkdir(exist_ok=True, parents=True)
    write(ledger, material)
    model.update(ledger=sha(ledger), cost=receipt(cg, start))
    write(target, model)
    print(part, sha(target), model["selection"], model.get("qualified"), model["cost"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
