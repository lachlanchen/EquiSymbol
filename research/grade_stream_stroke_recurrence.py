"""Evaluate cross-font transfer only after three replies and three reorderings per input."""

from __future__ import annotations

import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from radial.stream_factor_code import Factors
from research import train_stream_stroke_recurrence as fit
from research import reserve_stream_stroke_recurrence as data
from research import emit_stream_stroke_recurrence as run
from research import check_stream_typebank as check_letters
from research import emit_stream_external_ink as previous
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows
from research.stream_print_bank import PUBLIC, check, QUERY
from research.stream_legend import sha, read, write

OUT = data.SOURCE / "result.json"
OLD = dict(
    original="18b2744e03a3471e9e30daf334cca39e25360120b02cfd1bcdb8514023f8f516",
    multiple="bddc954169225d7c99f900c6e5ef95c5a878be29d872ec7b31c112c0192f8b8b",
)
SEED = 20270131


def verify_plane(rows, rec, root, case, arm, reference=None):
    n = rec["entries"]
    if rec["n"] != len(rows) or n < 1 or reference is not None and n != len(reference):
        raise ValueError("bad panel")
    unique = ties = 0
    for step, kind in enumerate(("natural", "moved")):
        info = rec[kind]
        base = root / f"{case}-{arm}-{kind}"
        packet = base.with_suffix(".bin")
        if sha(packet) != info["packet"]:
            raise ValueError("packet digest")
        recovery = Factors(n).recover(packet.read_bytes())
        if any(x or y for x, y in recovery.errors) or len(recovery.ids) != len(rows):
            raise ValueError("address corruption")
        frames = None if reference is None else data.unpack(base.with_suffix(".zip"), info["frames"])
        if frames is not None and len(frames) != len(rows):
            raise ValueError("frames")
        for i, (row, a) in enumerate(zip(rows, recovery.ids, strict=True)):
            pair = row["arms"][arm]
            r = pair[kind]
            if r["address"] != a or r["margin"] < 0 or not np.isfinite([r["margin"], r["score"]]).all():
                raise ValueError("incorrect address")
            pos = (a - step) % n
            if frames is not None and (
                r["answer"] != frames.cells[i].digest or reference.cells[pos].digest != r["answer"]
            ):
                raise ValueError("wrong source pixels")
            if step and pos != pair["natural"]["address"]:
                if min(r["margin"], pair["natural"]["margin"]) > 0:
                    unique += 1
                else:
                    ties += 1
    if {k: v for k, v in [("ties", ties), ("unique", unique)] if v} != rec["changed"]:
        raise ValueError("inconsistent bank rotation")
    return dict(unique=unique, ties=ties)


def old_positions(case, items):
    tech = previous.FREEZE if case == "original" else PUBLIC / "letters.json"
    if sha(tech) != OLD[case]:
        raise ValueError("original signature")
    old = read(tech)
    assert old["fit"] == data.LARGE
    evidence = (
        load_rows(previous.LEDGER, old["roster"])
        if case == "original"
        else load_rows(check_letters.ANSWERS, old["ledger"])
    )
    for row, prev in zip(items, evidence, strict=True):
        if row["query"] != prev["query"]:
            raise ValueError("source changed")
        for arm, k in (("large", "learned"), ("raw", "raw")):
            v = prev["answers"][k]["address"] if case == "original" else prev["arms"][k]["values"]
            if v != row["arms"][arm]["natural"]["address"]:
                raise ValueError(f"original disagreement on {case}/{arm}/{row['index']}")


def lock(pin):
    if not __debug__ or sha(run.FREEZE) != pin:
        raise ValueError("unsigned definitions")
    r = read(run.FREEZE)
    assert r["code"] == run.method() and r["large"] == data.LARGE and sha(fit.FIT) == r["fit"]
    assert read(fit.FIT)["bindings"] == fit.bindings() and sha(run.BINARY) == r["package"]
    assert fit.RESERVED == r["reservation"]
    bank, probes = data.inputs(fit.RESERVED)
    rows = list(load_rows(run.OUTPUT, r["ledger"]))
    n = check(fit.PINS, QUERY)
    with np.load(QUERY, allow_pickle=False) as q:
        digests = [sha256(x.tobytes()).hexdigest() for x in q["images"]]
    assert len(rows) == r["count"] == sum(map(len, probes.values())) + n["queries"]
    out = {}
    changes = {}
    for case in run.SETS:
        group = [x for x in rows if x["panel"] == case]
        hashes = digests if case == "multiple" else [g.digest for g in probes[case].cells]
        assert len(group) == len(hashes) and len(set(hashes)) == len(hashes)
        assert [x["index"] for x in group] == list(range(len(group)))
        assert [x["query"] for x in group] == hashes
        changes[case] = {
            k: verify_plane(
                group, r["panels"][case][k], run.PAPER, case, k, None if case == "multiple" else bank
            )
            for k in run.ARMS
        }
        if case in OLD:
            old_positions(case, group)
        out[case] = group
    return out, changes, bank, probes, r


def pair(h1, h0, firsts, weights):
    raw = h1.astype("f8") - h0.astype("f8")
    delta = np.bincount(firsts, weights=raw) / weights
    n = len(weights)
    rng = np.random.Generator(np.random.PCG64(SEED))
    # Each possible resampled identity has one delta. A multinomial draw over
    # the distinct values is equivalent to drawing n identities with replacement.
    grid, freq = np.unique(delta, return_counts=True)
    values = rng.multinomial(n, freq / n, size=10000)
    distribution = (values * grid).sum(1) / n
    return dict(
        mean=float(delta.mean()),
        interval=np.percentile(distribution, [2.5, 97.5]).tolist(),
        gains=int((raw > 0).sum()),
        losses=int((raw < 0).sum()),
        improved=int((delta > 0).sum()),
        declined=int((delta < 0).sum()),
        equal=int((delta == 0).sum()),
    )


def summarize(rows, gold):
    assert len(rows) == len(gold) and len(rows)
    _, firsts, counts = np.unique(gold, return_inverse=True, return_counts=True)
    firsts = firsts.reshape(-1)
    hits = {}
    arms = {}
    for arm in run.ARMS:
        answers = [r["arms"][arm]["natural"] for r in rows]
        corr = np.array([r["address"] for r in answers]) == gold
        hits[arm] = corr
        means = np.bincount(firsts, weights=corr) / counts
        arms[arm] = dict(
            correct=int(corr.sum()),
            rate=float(corr.mean()),
            mean_by_identity=float(means.mean()),
            ties=sum(v["margin"] == 0 for v in answers),
            all_faces=int((means == 1).sum()),
        )
    tests = {k: pair(hits["small"], hits[k], firsts, counts) for k in ("large", "raw")}
    first = {}
    for which, pattern in (
        ("gain", (True, False)),
        ("loss", (False, True)),
        ("both", (True, True)),
        ("neither", (False, False)),
    ):
        ids = np.flatnonzero((hits["small"] == pattern[0]) & (hits["large"] == pattern[1]))
        first[which] = rows[int(ids[0])]["index"] if len(ids) else None
    return dict(
        n=len(rows),
        identities=len(counts),
        arms=arms,
        paired=tests,
        first=first,
        passed=bool(tests["large"]["interval"][0] > -0.02 and tests["raw"]["interval"][0] > 0),
    )


def main(pin):
    started = perf_counter()
    cg = cpu()
    if OUT.exists():
        raise FileExistsError(OUT)
    rows, changes, bank, probes, freeze = lock(pin)
    s = data.authenticate(fit.RESERVED)
    assert sha(data.GOLD) == s["truth"] and sha(data.earlier.PAIRS) == read(data.earlier.SOURCE)["truth"]
    old = read(data.earlier.PAIRS)
    extra = read(data.GOLD)
    matched = np.array(extra["query_positions"])
    assert len(np.unique(matched)) == len(matched) == len(probes["light"])
    assert np.array_equal(np.array(old["targets"])[matched], extra["targets"])
    assert sorted(old["targets"]) == list(range(len(bank)))
    with np.load(QUERY, allow_pickle=False) as q:
        gold = dict(
            original=np.asarray(old["targets"]),
            light=np.asarray(extra["targets"]),
            multiple=q["addresses"],
        )
        faces = q["faces"]
    reports = {k: summarize(rows[k], gold[k]) for k in run.SETS}
    assert reports["multiple"]["identities"] == 1360 and reports["multiple"]["n"] == 2119
    by_face = {}
    for idx in np.unique(faces):
        selected = np.flatnonzero(faces == idx)
        by_face[str(idx)] = summarize(
            [rows["multiple"][i] for i in selected], gold["multiple"][selected]
        )
    original_same = summarize([rows["original"][i] for i in matched], gold["original"][matched])
    fonts = {}
    for arm in run.ARMS:

        def hits(k, order):
            return np.array([rows[k][i]["arms"][arm]["natural"]["address"] == gold[k][i] for i in order])

        fonts[arm] = pair(
            hits("light", range(len(matched))),
            hits("original", matched),
            np.arange(len(matched)),
            np.ones(len(matched)),
        )
    examples = {}
    for k, view in probes.items():
        for name, z in reports[k]["first"].items():
            if z is None:
                continue
            row = rows[k][z]
            entry = {a: bank.cells[row["arms"][a]["natural"]["address"]] for a in run.ARMS}
            entry.update(source=view.cells[z], reference=bank.cells[gold[k][z]])
            files = {}
            for label, cell in entry.items():
                path = data.SOURCE / "examples" / f"{k}-{name}-{label}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as f:
                    f.write(next(data.Folio((cell,)).pages()))
                assert data.Folio.join([path.read_bytes()]).cells[0].digest == cell.digest
                files[label] = dict(name=path.name, sha=sha(path), image=cell.digest)
            examples[k + "/" + name] = dict(index=z, files=files)
    weights = read(fit.FIT)
    original = read(large_path := fit.original.FIT)
    assert sha(large_path) == data.LARGE
    param = weights["parameters"]
    accepted = (
        s["enough"]
        and all(m["passed"] for m in reports.values())
        and param * 100 <= original["parameters"]
        and not any(x["unique"] for d in changes.values() for x in d.values())
    )
    result = dict(
        freeze=pin,
        code=sha(Path(__file__)),
        seed=SEED,
        draws=10000,
        original_decisions_reproduced=OLD,
        changes=changes,
        results=reports,
        multiple_by_face=by_face,
        original_common=original_same,
        light_minus_original=fonts,
        examples=examples,
        parameters=[param, original["parameters"]],
        buffers=weights["buffer_elements"],
        files=[weights["state_bytes"], original["state_bytes"]],
        deployment=[freeze["package_bytes"], original["state_bytes"]],
        multiple_index_bytes=[weights["means_bytes"], original["means_bytes"]],
        passed=bool(accepted),
        cost=receipt(cg, started),
    )
    write(OUT, result)
    print(sha(OUT), bool(accepted), result["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
