"""Read signed outputs and compare character, abstention and exact image endpoints."""

from collections import Counter, defaultdict
import sys
import time
import numpy as np
from research.emit_stream_brush import PREP, DIR, HOME, INPUT, FREEZE, LEDGER, ADDRESS, RELEASE, verify
from research.check_stream_seven_scripts import HT
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write

OUTPUT = HOME / "result.json"
MARKS = DIR / "grades.jsonl.gz"
SEED = 73621
ARMS = ("camera", "old", "direct", "nested32", "nested64", "nested128", "selected", "declared", "moved")
BASES = ("camera", "old", "direct", "moved")
ARCHIVES = ("bei", "tie")
SCRIPT = {"篆书": "seal", "隶书": "clerical"}


def addresses(hold):
    if not hold or sha(FREEZE) != hold:
        raise ValueError("Locked answers required")
    doc = read(FREEZE)
    r = doc["inputs"]
    v, s = verify(r["selection"], r["model"])
    assert s == r and r["preparation"] == INPUT
    rows = list(load_rows(DIR / "records.jsonl.gz", read(PREP)["ledger"]))
    raw = list(load_rows(LEDGER, doc["answers"]))
    assert len(rows) == len(raw) == doc["n"] == 7020
    for i, (k, a) in enumerate(zip(rows, raw, strict=True)):
        assert k["sha"] == a["file"] and k["shape"] == a["prior"]["shape"] and i == a["index"]
        assert k["rgba"] == a["reading"]["rgba"] == a["prior"]["visual"]["rgba"]
        assert k["size"] == a["reading"]["size"] == a["prior"]["visual"]["size"]
    return rows, raw, v


def next_other(entries):
    if len(set(entries)) < 2:
        raise ValueError("No distinct pictures")
    donor = np.roll(np.arange(len(entries)), -1).tolist()
    for k in range(len(donor)):
        while entries[k] == entries[donor[k]]:
            donor[k] = (donor[k] + 1) % len(donor)
    return donor


def success(a, b, c, old, alphabet):
    t = a["c"]
    pre = b["prior"]
    hyp = b["reading"]
    expected = SCRIPT.get(a["kind"])
    targets = dict(
        camera=[pre["text"]],
        old=pre["diagnostic"],
        direct=b["direct"],
        **{"nested" + w: v for w, v in b["nested"].items()},
        selected=hyp["guesses"],
        declared=[hyp["text"]],
        moved=c["reading"]["guesses"],
    )
    assert tuple(targets) == ARMS
    assert hyp["text"] is None or hyp["text"] == hyp["guesses"][0]
    assert all(len(q) >= 1 for q in targets.values())
    return dict(
        c=t,
        hand=a["hand"],
        condition=a["grade"],
        kind=a["kind"],
        clean=a["clean"],
        listed=t in alphabet,
        previously=t in old,
        right={k: v[0] == t for k, v in targets.items()},
        five={k: t in v for k, v in targets.items() if len(v) == 5},
        issued=hyp["text"] is not None,
        group=hyp["group"],
        prior_camera=pre["original"],
        carried=pre["visual"]["retained"],
        available_stage=expected is not None,
        stage_correct=expected is not None and expected == pre["category"],
        selective_camera=pre["strict"] == t,
        rotated_to_same=c["reading"]["guesses"][0] == hyp["guesses"][0],
        retained_confidence=hyp["confidence"],
    )


def summary(rows):
    keys = (
        "issued",
        "group",
        "listed",
        "previously",
        "prior_camera",
        "carried",
        "available_stage",
        "stage_correct",
        "selective_camera",
        "rotated_to_same",
    )
    a = dict(n=len(rows), hands=len(set(v["hand"] for v in rows)), heads=len(set(v["c"] for v in rows)))
    for k in keys:
        a[k] = sum(v[k] for v in rows)
    for k in ("right", "five"):
        a[k] = {m: sum(v[k][m] for v in rows) for m in rows[0][k]}
    return a


def contrast(rows, axis, ref="selected", comparisons=BASES):
    labels = sorted({r[axis] for r in rows})
    index = {k: i for i, k in enumerate(labels)}
    ids = np.asarray([index[r[axis]] for r in rows])
    n = len(index)
    weights = np.bincount(ids)
    d = np.asarray([[int(z["right"][ref]) - int(z["right"][h]) for h in comparisons] for z in rows])
    delta = np.zeros((n, len(comparisons)), dtype=np.int32)
    np.add.at(delta, ids, d)
    rng = np.random.default_rng(SEED)
    contrasts = []
    for _ in range(100):
        s = rng.integers(n, size=(100, n))
        contrasts.append(delta[s].sum(1) / weights[s].sum(1, keepdims=True))
    ci = np.percentile(np.concatenate(contrasts), [2.5, 97.5], axis=0)
    return {
        m: dict(
            n=len(d),
            groups=n,
            point=float(d[:, j].mean()),
            gain=int((d[:, j] > 0).sum()),
            loss=int((d[:, j] < 0).sum()),
            interval=ci[:, j].tolist(),
        )
        for j, m in enumerate(comparisons)
    }


def report(rows, raw, targets, old, alphabet):
    donor = next_other([s["shape"] for s in rows])
    graded = [success(a, b, raw[k], old, alphabet) for a, b, k in zip(rows, raw, donor, strict=True)]
    details = defaultdict(list)
    for x in graded:
        for t in ["kind", "condition", "listed", "previously"]:
            details[t + "=" + str(x[t])].append(x)
    chosen = [v for v in graded if v["clean"]]
    assert len(chosen) == targets
    comparable = {axis: contrast(chosen, axis) for axis in ["hand", "c"]}
    retained = {axis: contrast(chosen, axis, "declared", ("camera", "old")) for axis in ["hand", "c"]}
    return graded, dict(
        primary=summary(chosen),
        complete=summary(graded),
        by={k: summary(v) for k, v in details.items()},
        label_collisions=sum(rows[i]["c"] == rows[j]["c"] for i, j in enumerate(donor)),
        contrasts=comparable,
        declared_contrasts=retained,
    )


def audit(raw, selection):
    arm = selection["choice"]
    changed = Counter()
    for a in raw:
        candidates = a["direct"] if arm == "direct128" else a["nested"][arm[6:]]
        y = a["reading"]["guesses"][0]
        for k, v in (("full_prefix", candidates[0]), ("linear", a["linear"]), ("fp64", a["fp64"])):
            changed[k] += int(y != v)
        if a["check"]:
            assert a["check"] == dict(recovered=63, rejected=64, changed=True)
    return dict(
        differences=changed,
        field_probes=sum(bool(z["check"]) for z in raw),
        equivalent=sum(changed.values()) == 0,
        worst_double=max(z["delta"] for z in raw),
        worst_single=max(z["float_error"] for z in raw),
    )


def main(pin):
    from research.stream_exam_kit import save_rows

    start = time.perf_counter()
    if not __debug__ or OUTPUT.exists() or MARKS.exists():
        raise FileExistsError(OUTPUT)
    rows, raw, selection = addresses(pin)
    old = set(read(HT / "alphabet.json"))
    alphabet = set(read(ADDRESS.parent / "names.json"))
    assert len(alphabet) == selection["export"]["classes"]
    assert sha(ADDRESS.parent / "names.json") == read(ADDRESS)["files"]["names.json"]
    code = audit(raw, selection)
    output = {}
    compact = True
    better = True
    all_marks = []
    for name, n in zip(ARCHIVES, [3235, 3779], strict=True):
        indices = [i for i, r in enumerate(rows) if r["corpus"] == name]
        part, result = report([rows[i] for i in indices], [raw[i] for i in indices], n, old, alphabet)
        output[name] = result
        all_marks.extend(
            dict(source=rows[i]["sha"], cohort=name, **v) for i, v in zip(indices, part, strict=True)
        )
        for comparisons in result["contrasts"].values():
            compact &= comparisons["direct"]["interval"][0] > -0.02
            better &= all(comparisons[k]["interval"][0] > 0 for k in ("camera", "old", "moved"))
    summary_ledger = save_rows(MARKS, all_marks)
    compressed = selection["export"]["width"] < 128 and compact
    write(
        OUTPUT,
        dict(
            freeze=pin,
            selected=sha(RELEASE),
            ledger=summary_ledger,
            code=sha(__file__),
            basis=code,
            transfer=better,
            smaller_comparable=compressed,
            sets=output,
            wall=time.perf_counter() - start,
        ),
    )
    print(sha(OUTPUT), code, better, compressed, [z["primary"]["right"] for z in output.values()])


if __name__ == "__main__":
    main(*sys.argv[1:])
