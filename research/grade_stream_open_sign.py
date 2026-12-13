"""Image-only comparisons from terminal optical evidence. No encoder execution."""

from __future__ import annotations
import gzip
import orjson
from time import perf_counter
import sys
import numpy as np

from radial.stream_open_sign import decode, unit, SCALE
from radial.glyph_sign import PRINT
from research import emit_stream_open_sign as emit
from research import train_stream_open_sign as training
from research.stream_heritage import roster, PUBLIC
from research.stream_open_sign_data import OUT, LOCAL, read, write, TARGET, sha, verify, reserved
from research.emit_stream_inline import cpu, receipt

SEED = 843004
REPS = 10000
SOURCE = "research/grade_stream_open_sign.py"
TEST = OUT / "result.json"


def query_labels(part, bank):
    abc = read(TARGET / "alphabet.json")
    index = {abc[k]: j for j, k in enumerate(bank["classes"])}
    family = {}
    name, labels, times, tags, hold = [], [], [], [], []
    for x in roster(part):
        name.append(family.setdefault(x["c"], len(family)))
        labels.append(index.get(x["c"], -1))
        times.append(x["stage"])
        tags.append(x["source"])
        hold.append(reserved(x["c"]))
    truth = np.array(labels)
    new = (truth >= 0) & bank["novel"][truth]
    old = (truth >= 0) & ~new
    return dict(
        identity=np.array(name),
        label=truth,
        time=np.array(times),
        tag=np.array(tags),
        known=old,
        novel=new,
        missing=truth < 0,
        reserved=np.asarray(hold),
    )


def conditions(bank, keys):
    cohorts = emit.groups(bank["novel"])
    party = np.full(len(bank["classes"]), -1, np.int32)
    fallback = {}
    for j, group in enumerate(cohorts):
        party[group] = j
        for u, v in zip(group, np.roll(group, -1), strict=True):
            fallback[int(u)] = int(bank["items"][bank["offsets"][v]])
    # Label only selects the declared gallery. Every query has already passed the eye.
    label = keys["label"]
    box = np.where(keys["novel"], party[label], -1)
    partner = np.full(len(label), -1)
    backup = np.full(len(label), -1)
    for j, group in enumerate(cohorts):
        positions = np.flatnonzero(box == j)
        for i, q in enumerate(positions):
            donor = next((z for z in np.roll(positions, -i - 1) if label[z] != label[q]), None)
            if donor is None:
                backup[q] = fallback[label[q]]
            else:
                partner[q] = donor
    source = np.asarray([r["source"] for r in roster("fit")])
    tags = keys["tag"]

    def different(k):
        out = np.zeros(len(label), bool)
        for q in np.flatnonzero(keys["novel"]):
            lo, hi = bank["offsets"][label[q] : label[q] + 2]
            examples = bank["items"][lo : min(hi, lo + k)]
            out[q] = (tags[q] != source[examples]).all()
        return out

    return dict(group=box, donor=partner, fallback=backup, across1=different(1), across5=different(5))


def categorical(scores):
    centered = (scores.astype(np.float64) - scores.max(1, keepdims=True)) * SCALE
    return 1.0 / np.exp(centered).sum(1)


def calibrate(quality, ok, allow, minimum):
    ids = np.flatnonzero(allow)
    idx = ids[np.argsort(-quality[ids], kind="stable")]
    hits = np.cumsum(ok[idx], dtype=np.int64)
    end = np.r_[quality[idx][:-1] > quality[idx][1:], True] if idx.size else np.empty(0, bool)
    eligible = np.flatnonzero(end & (100 * hits >= minimum * np.arange(1, len(idx) + 1)))
    if not eligible.size:
        return None
    j = eligible[-1]
    return float(quality[idx[j]])


def rate(ok, s):
    seen = int(s.sum())
    good = int(ok[s].sum())
    return dict(n=seen, hits=good, fraction=(good / seen if seen else None))


def selective(ok, quality, accept, threshold=None, target=92, development=False):
    if development:
        threshold = calibrate(quality, ok, accept, target)
    keep = (quality >= threshold) & accept if threshold is not None else np.zeros_like(ok, dtype=bool)
    return keep, dict(
        threshold=threshold,
        coverage=float(keep.mean()),
        labeled=rate(ok, keep),
        total=rate(ok, np.ones(len(ok), bool)),
    )


def compare(a, b, scope, keys):
    ids = np.flatnonzero(scope)
    if len(ids) == 0:
        return None
    _, address = np.unique(keys["identity"][ids], return_inverse=True)
    n = np.bincount(address)
    change = a[ids].astype(int) - b[ids].astype(int)
    delta = np.bincount(address, weights=change)
    rng = np.random.default_rng(SEED)
    draw = []
    for start in range(0, REPS, 256):
        mapped = rng.integers(len(n), size=(min(256, REPS - start), len(n)))
        draw.extend(delta[mapped].sum(1) / n[mapped].sum(1))
    return dict(
        current=int(a[ids].sum()),
        prior=int(b[ids].sum()),
        n=len(ids),
        labels=len(n),
        gains=int((change > 0).sum()),
        losses=int((change < 0).sum()),
        delta=float(change.mean()),
        bounds=np.quantile(draw, [0.025, 0.975]).tolist(),
    )


def rank(query, directions, slots, top=5):
    refs = directions[slots]
    if len(refs) < top or top < 1:
        raise ValueError("Need distinct candidates")
    values = []
    for head in range(0, len(query), 192):
        sub = query[head : head + 192]
        raw = sub @ refs.T
        ranks = []
        pos = np.arange(len(sub))
        confidence = categorical(raw)
        high = raw.max(1)
        for _ in range(top):
            idx = raw.argmax(1)
            raw[pos, idx] = -np.inf
            ranks.append(slots[idx])
        values.append((np.column_stack(ranks), confidence, high, raw.max(1)))
    return tuple(np.concatenate(x) for x in zip(*values, strict=True))


def independent_scores(arm, part):
    q = np.load(LOCAL / (arm + "-" + part + ".npz"))
    z = q["z"]
    g = q["kind"].astype(np.float64)
    e = np.exp(g - g.max(1, keepdims=True))
    confidence = e[:, :PRINT].sum(1) / e.sum(1)
    return z, g.argmax(1), confidence


def local_ranking(z, centers, bank, keys, condition, examples):
    clusters = emit.groups(bank["novel"])
    selected = np.flatnonzero(keys["novel"])
    final = np.full((len(z), 5), -1)
    wrong = np.full(len(z), -1)
    confidences = np.full(len(z), np.nan)
    for j, cols in enumerate(clusters):
        idx = np.flatnonzero(condition["group"] == j)
        if not len(idx):
            continue
        result, p, _, _ = rank(z[idx], centers, cols)
        final[idx] = result
        confidences[idx] = p
        donor = condition["donor"][idx]
        other = z[donor].copy()
        fallback = donor < 0
        if fallback.any():
            other[fallback] = examples[condition["fallback"][idx[fallback]]]
        wrong[idx] = rank(other, centers, cols, 1)[0][:, 0]
    assert np.isfinite(confidences[selected]).all() and (wrong[selected] >= 0).all()
    return final, confidences, wrong


def earlier(part, keys):
    receipt = PUBLIC / (part + ".json")
    assert (
        sha(receipt)
        == dict(
            dev="9193256ff6aaf9ed7919ad191369db5c01565795c630ca062fcc8e7cdce4171c",
            test="26ab48058d50c21e4ac46cc2a0b7aec4951e27513ffee8c132778e3c12bcef49",
        )[part]
    )
    path = TARGET / (part + "-grades.jsonl.gz")
    assert sha(path) == read(receipt)["grades"]
    labels = []
    with gzip.open(path, "rb") as f:
        for i, r in enumerate(roster(part)):
            row = orjson.loads(next(f))
            assert (
                row["source"] == r["sha"]
                and row["target"] == r["c"]
                and row["known"] == (not keys["missing"][i])
            )
            labels.append(row["labels"][0] == r["c"])
    if part == "test":
        assert len(labels) == 13701 and sum(labels) == 10254
    return np.array(labels, dtype=bool)


def field_scores(top, mask, keys):
    ok = top[:, 0] == keys["label"]
    hits = ((top == keys["label"][:, None]) & (top >= 0)).any(1)
    v = rate(ok, mask)
    v["first_five"] = int(hits[mask].sum())
    if v["n"]:
        _, inverse = np.unique(keys["identity"][mask], return_inverse=True)
        v["macro"] = float((np.bincount(inverse, weights=ok[mask]) / np.bincount(inverse)).mean())
        v["classes"] = int(inverse.max()) + 1
    return v


def domains(keys, scope):
    return {tag: scope & (keys["tag"] == tag) for tag in sorted(set(keys["tag"].tolist()))}


def crossing(regular, packed, keys, scope):
    a, p, high, runner = regular
    b, q, alt, next_ = packed
    x = a[:, 0] == keys["label"]
    y = b[:, 0] == keys["label"]
    change = (a[:, 0] != b[:, 0]) & scope
    return dict(
        differences=int(change.sum()),
        gains=int((~x & y & scope).sum()),
        losses=int((x & ~y & scope).sum()),
        raw=field_scores(a, scope, keys),
        packed=field_scores(b, scope, keys),
    )


def stage_report(kind, keys):
    times = keys["time"]
    return rate(kind == times, times >= 0)


def partial(arm, part, bank, keys, cond, overlap, held, log):
    table = np.load(LOCAL / (arm + "-dictionary.npz"))
    examples = np.load(LOCAL / (arm + "-supports.npy"), mmap_mode="r")
    z, kind, _ = independent_scores(arm, part)
    total = np.ones(len(z), bool)
    assert keys["novel"].any() and keys["missing"].any()
    q = keys["novel"]
    old = keys["known"]
    y = keys["label"]
    slots = np.arange(len(bank["classes"]))
    add = bank["novel"]
    cards = {str(k): dict() for k in emit.SHOTS}
    base = rank(z, decode(table["packed5"]), slots[~add])
    begin = base[0][:, 0] == y
    prefix = arm + "_"
    log[prefix + "category"] = kind
    log[prefix + "original"] = base[0]
    info = dict(before=field_scores(base[0], old, keys), stage=stage_report(kind, keys), examples=cards)
    winners = {}
    for number in emit.SHOTS:
        key = str(number)
        prefix = arm + "_" + key + "_"
        across = q & cond["across" + key]
        extra = cards[key]
        for name in ("plain", "packed"):
            ref = table[name + key]
            if name == "packed":
                ref = decode(ref)
            all_rows = rank(z, ref, slots)
            only = rank(z, ref, slots[add])
            loc, conf, wrong = local_ranking(z, ref, bank, keys, cond, examples)
            log[prefix + name + "_all"] = all_rows[0]
            log[prefix + name + "_new"] = only[0]
            log[prefix + name + "_local"] = loc
            log[prefix + name + "_exchange"] = wrong
            log[prefix + name + "_confidence"] = conf
            if name == "plain":
                raw = (all_rows, only, (loc, conf, None, None))
                continue
            extra["quantization"] = dict(
                all=crossing(raw[0], all_rows, keys, total),
                new=crossing(raw[1], only, keys, q),
                local=crossing(raw[2], (loc, conf, None, None), keys, q),
            )
            extra["by_source"] = {
                k: field_scores(all_rows[0], a, keys) for k, a in domains(keys, q).items()
            }
            extra["all_labels"] = field_scores(all_rows[0], total, keys)
            extra["old_labels"] = field_scores(all_rows[0], old, keys)
            extra["new_labels"] = field_scores(all_rows[0], q, keys)
            extra["new_with_missing"] = field_scores(all_rows[0], keys["reserved"], keys)
            extra["old_with_missing"] = field_scores(all_rows[0], ~keys["reserved"], keys)
            now = all_rows[0][:, 0] == y
            # Adding slots cannot improve the top-one identity of an old class.
            assert not (old & now & ~begin).any()
            extra["old_losses"] = int((old & begin & ~now).sum())
            extra["false_additions_on_old"] = int((old & add[all_rows[0][:, 0]]).sum())
            extra["new_called_old"] = int((q & ~add[all_rows[0][:, 0]]).sum())
            extra["unavailable_called_new"] = int((keys["missing"] & add[all_rows[0][:, 0]]).sum())
            score = dict(all=now, new=only[0][:, 0] == y, local=loc[:, 0] == y)
            winners[key] = score
            extra["cross_collection"] = {mode: rate(ok, across) for mode, ok in score.items()}
            extra["exchanged_local"] = rate(wrong == y, q)
            extra["dice"] = {}
            for mode in score:
                dice = overlap[mode + key]
                if mode == "local":
                    dice = dice[np.arange(len(q)), cond["group"]]
                correct = dice == y
                log[prefix + "dice_" + mode] = dice
                extra["dice"][mode] = dict(
                    overall=compare(score[mode], correct, q, keys),
                    cross_collection=compare(score[mode], correct, across, keys),
                )
            if number == 5:
                threshold = held["local"]["threshold"] if held else None
                allow, curve = selective(
                    score["local"][q],
                    conf[q],
                    np.ones(q.sum(), bool),
                    threshold,
                    development=part == "dev",
                )
                info["local"] = curve
                safe = np.zeros_like(y, dtype=bool)
                safe[q] = allow
                log[prefix + "local_accepted"] = safe
                info["fallback_controls"] = int((cond["fallback"] >= 0).sum())
    info["five_minus_one"] = {
        mode: compare(winners["5"][mode], winners["1"][mode], q, keys) for mode in winners["1"]
    }
    return info, winners


def withheld(part, bank, keys, log):
    held = read(emit.FIRST)["measurements"] if part == "test" else None
    cond = conditions(bank, keys)
    log.update(cond)
    overlap = np.load(LOCAL / ("overlap-" + part + ".npz"))
    measurements = {}
    scores = {}
    for arm in emit.MODES["initial"]:
        t = perf_counter()
        info, winners = partial(
            arm, part, bank, keys, cond, overlap, None if held is None else held[arm], log
        )
        measurements[arm] = info
        scores[arm] = winners
        print(
            part,
            arm,
            "novel",
            info["examples"]["5"]["new_labels"],
            "local",
            info["local"],
            perf_counter() - t,
            flush=True,
        )
    correct = {arm: x["examples"]["5"]["new_labels"]["hits"] for arm, x in measurements.items()}
    treatment = {
        k: {
            mode: compare(scores["paired"][k][mode], scores["ordinary"][k][mode], keys["novel"], keys)
            for mode in ("all", "new", "local")
        }
        for k in ("1", "5")
    }
    return dict(measurements=measurements, correct=correct, effects=treatment)


def audit_margins(query, compressed, original, top):
    # Binary32 operands cast to binary64 for the offline bound. Coordinates ≤1.0001.
    # Use a 1e-9 guard, compare scores for every challenger and check the observed differences.
    u = compressed.astype(np.float64)
    z = original.astype(np.float64)
    assert np.max(np.abs(u)) <= 1.0001 and np.max(np.abs(z)) <= 1.0001
    error = np.linalg.norm(z - u, axis=1) + 1.0e-12
    rows = []
    holds = 0
    maximum = 0.0
    for h in range(0, len(query), 96):
        q = query[h : h + 96].astype(np.float64)
        pred = top[h : h + len(q), 0]
        lim = (np.linalg.norm(q, axis=1) + 1.0e-12)[:, None] * error
        score = q @ u.T
        initial = q @ z.T
        r = np.arange(len(q))
        assert (np.abs(score - initial) <= lim + 1.0e-10).all()
        floor = score[r, pred] - lim[r, pred]
        upper = score + lim
        upper[r, pred] = -np.inf
        gap = floor - upper.max(1)
        good = gap > 1.0e-9
        assert np.all(initial.argmax(1)[good] == pred[good])
        rows.append(gap)
        maximum = max(maximum, float(np.max(np.abs(initial - score))))
        holds += int(good.sum())
    return np.concatenate(rows), dict(
        positions=len(query),
        sufficient=holds,
        guard=1.0e-9,
        greatest_error=maximum,
        max_euclidean_perturbation=float(error.max()),
    )


def deployment(part, bank, keys, log):
    old = earlier(part, keys)
    features, kind, typical = independent_scores("all", part)
    table = np.load(LOCAL / "all-dictionary.npz")
    dense = table["plainfull"]
    packed = decode(table["packedfull"])
    slots = np.arange(len(bank["classes"]))
    ref = rank(features, dense, slots)
    top = rank(features, packed, slots)
    # The temporary training table has a different private order and includes printed-only candidates.
    raw = training.paths("all")[1].with_suffix(".table.npy")
    assert sha(raw) == read(training.paths("all")[0])["head"]
    proxies = unit(np.load(raw))
    values = np.load(LOCAL / "full-mapping.npy")
    prior = rank(features, proxies, np.arange(len(values)))
    labels = values[prior[0]]
    actual = np.array([r["label"] for r in roster(part)])
    proxy = labels[:, 0] == actual
    allrows = np.ones(len(features), bool)
    exact = top[0][:, 0] == keys["label"]
    levels = top[1] * typical
    cut = read(emit.CAL)["all"]["retained"]["threshold"] if part == "test" else None
    approved, summary = selective(exact, levels, kind < PRINT, cut, 95, part == "dev")
    gaps, audit = audit_margins(features, packed, dense, top[0])
    stable = gaps > audit["guard"]
    assert (ref[0][stable, 0] == top[0][stable, 0]).all()
    log.update(
        predecessor=old,
        full_temporary=labels,
        full_plain=ref[0],
        full_packed=top[0],
        full_prob=levels,
        full_kind=kind,
        full_retained=approved,
        full_sufficient_margin=gaps,
    )
    scopes = domains(keys, allrows)
    return dict(
        overall=field_scores(top[0], allrows, keys),
        retained=summary,
        retained_unavailable=int((keys["missing"] & approved).sum()),
        accepted_by_source={s: rate(exact, scope & approved) for s, scope in scopes.items()},
        stage=stage_report(kind, keys),
        versus_predecessor=compare(exact, old, allrows, keys),
        by_source={s: compare(exact, old, scope, keys) for s, scope in scopes.items()},
        by_support=dict(
            known=field_scores(top[0], ~keys["missing"], keys),
            absent=field_scores(top[0], keys["missing"], keys),
        ),
        quantization=crossing(ref, top, keys, allrows),
        geometric_certificate=audit,
        versus_discarded_table=compare(exact, proxy, allrows, keys),
        table_first_five=int((labels == actual[:, None]).any(1).sum()),
    )


def decide(test, chosen):
    x = test["all"]
    current = test["measurements"][chosen]
    local = current["examples"]["5"]
    comp = local["dice"]["local"]["overall"]
    opt = current["local"]
    stage = dict(
        compare_dice=comp["bounds"][0] > 0,
        local_accuracy=comp["current"] / comp["n"] >= 0.7,
        accepted_precision=(opt["labeled"]["fraction"] or 0) >= 0.90,
        coverage=opt["coverage"] >= 0.4,
    )
    full = dict(
        compare_earlier=x["versus_predecessor"]["bounds"][0] > 0,
        accepted_precision=(x["retained"]["labeled"]["fraction"] or 0) >= 0.94,
        accepted_correct=x["retained"]["labeled"]["hits"] >= 8582,
        unseen_errors=x["retained_unavailable"] <= 6,
    )
    return dict(
        auxiliary=test["effects"]["5"]["all"]["bounds"][0] > 0,
        selected_on_dev=chosen,
        local_tests=stage,
        local_eligible=all(stage.values()),
        deployed_tests=full,
        isolated_eligible=all(full.values()),
    )


def evaluate(phase, pin):
    t = perf_counter()
    cg = cpu()
    path = dict(initial=emit.FIRST, deployment=emit.CAL, test=TEST)[phase]
    if path.exists():
        raise ValueError("Closed phase")
    projection = emit.evidence(phase, pin)
    verify(training.INPUT)
    part = "test" if phase == "test" else "dev"
    if phase != "initial":
        assert sha(emit.FIRST) == projection["bindings"][str(emit.FIRST)]
        assert read(emit.FIRST)["implementation"] == sha(SOURCE)
        emit.evidence("initial", read(emit.FIRST)["states"])
    if phase == "test":
        assert sha(emit.CAL) == projection["bindings"][str(emit.CAL)]
        assert read(emit.CAL)["implementation"] == sha(SOURCE)
        emit.evidence("deployment", read(emit.CAL)["states"])
    bank = dict(np.load(emit.BASE))
    keys = query_labels(part, bank)
    log = keys.copy()
    report = dict(
        phase=phase,
        states=pin,
        source=training.INPUT,
        part=part,
        implementation=sha(SOURCE),
        fits=projection["fits"],
        counts={k: int(keys[k].sum()) for k in ("known", "novel", "missing", "reserved")},
    )
    if phase != "deployment":
        report.update(withheld(part, bank, keys, log))
    if phase == "initial":
        chosen = max(training.ARMS[:2], key=lambda k: report["correct"][k])
        report.update(setting="partial", chosen=chosen)
        print("selection", chosen, report["correct"], flush=True)
    else:
        result = deployment(part, bank, keys, log)
        report.update(all=result, decision=sha(emit.FIRST))
        print("full", result["overall"], result["retained"], flush=True)
        if phase == "test":
            report.update(calibration=sha(emit.CAL), outcome=decide(report, read(emit.FIRST)["chosen"]))
            print("gates", report["outcome"], flush=True)
    saved = LOCAL / (phase + "-observations.npz")
    np.savez(saved, **log)
    cost = receipt(cg, t)
    assert cost["swap_bytes"] == 0
    report.update(ledger=sha(saved), cost=cost)
    write(path, report)
    print("scored", sha(path), cost, flush=True)


if __name__ == "__main__":
    evaluate(*sys.argv[1:])
