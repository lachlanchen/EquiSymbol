"""Paired scoring on every sign and every eligible labelled and unlabelled bone."""

from collections import Counter, defaultdict
import gzip
import sys
import time
import orjson

import numpy as np
import cv2

from radial.stream_raster import Tiles
from research.emit_stream_tracing import sealed, FREEZE, PANELS, stamp
from research.stream_bone_pairs import (
    PUBLIC,
    LOCAL,
    PROJECT,
    inventory,
    sha,
    arrays,
    panel,
    take,
    partition,
    write,
    cpu,
    receipt,
)
from research.train_stream_tracing import select_field, threshold, dice, macro

SCORES = PUBLIC / "result.json"
ROWS = LOCAL / "results.jsonl.gz"
DRAWS = 10000
SEED = 20261229


def group_stats(x, pieces):
    a = np.stack([x[g].mean(axis=0) for g in pieces])
    return float(a.mean()), a


def difference(d, idx):
    return dict(mean=float(d.mean()), ci=np.quantile(d[idx].mean(1), [0.025, 0.975]).tolist())


def proximity(pred, target):
    # Count any pixel within the closed radius-two disc. No one-to-one stroke correspondence claimed.
    i, j = np.ogrid[-2:3, -2:3]
    disk = np.uint8(i * i + j * j <= 4)

    def cover(a):
        # Make a separate border for every glyph.
        return np.stack(
            [
                cv2.dilate(np.uint8(im), disk, borderType=cv2.BORDER_CONSTANT, borderValue=0) != 0
                for im in a
            ]
        )

    return (cover(target) & pred).sum((1, 2)), (cover(pred) & target).sum((1, 2))


def evaluate(y, p, gg):
    hit = (y & p).sum((1, 2))
    area = p.sum((1, 2))
    truth = y.sum((1, 2))
    h, r = proximity(p, y)
    score = dice(p, y)
    mean, samples = group_stats(score, gg)
    exact = 2 * hit == truth + area
    return (
        dict(
            dice=mean,
            pooled_dice=float(2 * hit.sum() / (truth.sum() + area.sum())),
            mean_over_signs=float(score.mean()),
            ink=int(area.sum()),
            target_ink=int(truth.sum()),
            intersection=int(hit.sum()),
            mean_sign_area=float(area.mean()),
            blank=int((area == 0).sum()),
            exact=int(exact.sum()),
            precision_at_two=float(h.sum() / max(1, area.sum())),
            recall_at_two=float(r.sum() / truth.sum()),
            precision_count=int(h.sum()),
            recall_count=int(r.sum()),
        ),
        samples,
        score,
    )


def bits(z, y, chunk=96):
    if z.shape != y.shape and z.shape != y.shape[1:]:
        raise ValueError("Incompatible ink scores")
    result = []
    for i in range(0, len(y), chunk):
        part = y[i : i + chunk]
        p = z if z.ndim == 2 else z[i : i + chunk]
        # Logits for foreground, in nats.
        signed = np.where(part, -p.astype("f8"), p.astype("f8"))
        nll = np.logaddexp(0.0, signed)
        result.extend(nll.mean((1, 2)) / np.log(2.0))
    return np.array(result)


def label_info(panels):
    name = "datasets/ilm_etym/zh/oracle_corpus.jsonl.gz"
    src = PROJECT / name
    assert sha(src) == inventory()["bindings"][name]
    wanted = {
        (row.piece, row.group, row.position): row.index for rows in panels.values() for row in rows
    }
    out = {}
    with gzip.open(src) as f:
        for line in f:
            r = orjson.loads(line)
            for j, g in enumerate(r["groups"]):
                for i, entry in enumerate(g["signs"]):
                    key = (r["piece"], j, i)
                    if key in wanted:
                        ix = wanted[key]
                        assert ix not in out
                        out[ix] = entry["label"] or None, entry["char"] or None
    assert len(out) == len(wanted)
    return {k: [out[row.index] for row in z] for k, z in panels.items()}


def category(ident, number):
    if not ident:
        return "without_id"
    if not number:
        return "unknown_id"
    if number == 1:
        return "singleton"
    return "two_to_nine" if number < 10 else "ten_or_more"


def subgroups(rows, values, frequency, table):
    groups = defaultdict(list)
    for i, (label, alias) in enumerate(rows):
        groups[category(label, frequency[label])].append(i)
        if not alias:
            groups["unassigned"].append(i)
        if alias and len(alias) != 1:
            groups["multiple_scalars"].append(i)
        if alias and alias not in table:
            groups["assigned_outside"].append(i)
        if not alias or alias not in table:
            groups["no_native_tile"].append(i)
        else:
            groups["in_table"].append(i)
    d = {
        k: dict(n=len(ix), per_sign_dice={a: float(x[ix].mean()) for a, x in values.items()})
        for k, ix in groups.items()
    }
    assert sum(d[k]["n"] for k in d if k in ("in_table", "no_native_tile")) == len(rows)
    return d


def masks(y):
    return {row.tobytes() for row in np.packbits(y.reshape(len(y), -1), axis=1)}


def unseen(y, bank):
    return np.array([row.tobytes() not in bank for row in np.packbits(y.reshape(len(y), -1), axis=1)])


def summary(y, x, out, pairs, ink, prior, settings, keys, counts, table):
    n = len(y)
    groups = partition(pairs)
    idx = np.random.default_rng(SEED).integers(0, len(groups), size=(DRAWS, len(groups)), dtype=np.int32)
    a = out["brush"]
    tested = dict(brush=a, threshold=out["threshold"], exchanged=a[out["donor"]], nearest=out["nearest"])
    assert np.array_equal(
        threshold(select_field(x, settings["plane"]), settings["q"], settings["flip"]),
        tested["threshold"],
    )
    trajectories = {}
    averages = {}
    pieces = {}
    for k, p in tested.items():
        assert p.shape == y.shape
        averages[k], pieces[k], trajectories[k] = evaluate(y, p, groups)
    diff = {k: difference(pieces["brush"] - q, idx) for k, q in pieces.items() if k != "brush"}
    ok = averages["brush"]["dice"] >= 0.40 and all(d["ci"][0] > 0 for d in diff.values())
    decoded = bits(out["score"], y)
    marginal = bits(prior, y)
    coding = dict(
        network=macro(decoded, groups),
        fixed=macro(marginal, groups),
        saved=difference(group_stats(marginal - decoded, groups)[1], idx),
    )
    novel = unseen(a, ink)
    assert unseen(y, ink).all()
    equality = (a == out["threshold"]).all((1, 2))
    sg = subgroups(keys, trajectories, counts, table)
    delta = trajectories["brush"] - trajectories["threshold"]
    first = {"first": 0}
    for tag, e in [
        ("gain", delta > 0),
        ("loss", delta < 0),
        ("without_assignment", [not a for _, a in keys]),
    ]:
        ranks = np.flatnonzero(e)
        if len(ranks):
            first[tag] = int(ranks[0])
    distinct = len(masks(a))
    procedure = dict(
        pairs=n,
        pieces=len(groups),
        methods=averages,
        brush_minus=diff,
        meets=ok,
        bits_per_pixel=coding,
        first=first,
        frequency_groups=sg,
        unique=distinct,
        new=int(novel.sum()),
        same_as_threshold=int(equality.sum()),
        same_as_midgray=int((a == (x > 127)).all((1, 2)).sum()),
        gains=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        ties=int((delta == 0).sum()),
    )
    ledger = []
    for i, row in enumerate(pairs):
        ledger.append(
            dict(
                piece=row.piece,
                group=row.group,
                position=row.position,
                output=stamp(a[i]),
                source=row.rubbing,
                reference=row.facsimile,
                training=int(out["address"][i]),
                exposure=category(keys[i][0], counts[keys[i][0]]),
                coded=keys[i][1] in table,
                scores={k: float(v[i]) for k, v in trajectories.items()},
                new=bool(novel[i]),
                brush=float(decoded[i]),
                marginal=float(marginal[i]),
            )
        )
    return procedure, ledger


def run(pin):
    start = time.perf_counter()
    cg = cpu()
    if SCORES.exists() or ROWS.exists():
        raise FileExistsError(SCORES)
    report, fit, method, result = sealed(pin)
    # First held target and editorial label access for this visual study.
    train = panel(report["source"], "train")
    labels = label_info(dict(train=train, **{k: z[0] for k, z in result.items()}))
    counts = Counter(v for v, _ in labels["train"] if v)
    table = Tiles.load().table
    reference = arrays(("facsimile",))["facsimile"]
    copies = take(reference, train, "facsimile") == 0
    witness = masks(copies)
    s = copies.sum(axis=0)
    prior = np.log((s + 1) / (len(train) - s + 1))
    summaries = {}
    with gzip.open(ROWS, "xb", compresslevel=5) as f:
        for k in PANELS:
            pairs, x, out = result[k]
            ids = out["address"]
            assert ids.shape == (len(x),) and ids.min() >= 0 and ids.max() < len(train)
            assert np.array_equal(copies[ids], out["nearest"])
            y = take(reference, pairs, "facsimile") == 0
            summary_record, ledger = summary(
                y, x, out, pairs, witness, prior, method, labels[k], counts, table
            )
            for r in ledger:
                f.write(orjson.dumps(dict(split=k, **r)) + b"\n")
            summaries[k] = summary_record
            print(
                k,
                summary_record["meets"],
                {m: v["dice"] for m, v in summary_record["methods"].items()},
                flush=True,
            )
    assert sha(FREEZE) == pin
    write(
        SCORES,
        dict(
            freeze=pin,
            input=report["fit"],
            training_targets=len(copies),
            training_distinct=len(witness),
            threshold=method,
            cutoff=fit["chosen"]["cutoff"],
            panels=summaries,
            draws=DRAWS,
            seed=SEED,
            paired_pass=all(v["meets"] for v in summaries.values()),
            ledger=sha(ROWS),
            scorer=sha(__file__),
            resources=receipt(cg, start),
        ),
    )
    print(sha(SCORES), receipt(cg, start))


if __name__ == "__main__":
    run(sys.argv[1])
