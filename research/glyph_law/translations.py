"""Score the frozen bilingual replies, preserving their actual missing/looped cells."""

from collections import Counter, defaultdict
import sys
from time import perf_counter
import numpy as np
from safetensors.numpy import load_file

from research import score_ilm_external as grade
from research.glyph_law import emit, inputs as src
from research.glyph_law.inputs import reserve
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows, save_rows
from radial.ilm import redraw

TASK = "translations"
ARMS = emit.COHORTS[TASK]
N = 10000
SEED = 8125902
LEDGER = src.LOCAL / "generation" / TASK / "grades.jsonl.gz"
RESULT = src.PUBLIC / TASK / "result.json"


def targets(prompts):
    # This is called only after check() authenticates every independent output.
    stamp = reserve.verify(src.PANEL)
    for key in ("answers", "rows"):
        assert sha(reserve.SOURCE / (key + ".json")) == stamp["files"][key]
    labels = read(reserve.SOURCE / "answers.json")
    original = read(reserve.SOURCE / "rows.json")
    x, y = reserve.base.materialize(original)
    if prompts != x or y != labels:
        raise ValueError("Source and target projection mismatch")
    return labels


def banks():
    # A literal inverse is a *second* spelling analysis. It uses the actual
    # bytes and never the author's intended name of an ambiguous class.
    assert sha(src.PAPER) == redraw.PAPER
    data = load_file(src.PAPER)
    parent = defaultdict(list)
    for stamp, name in zip(data["palette"], data["codepoints"], strict=True):
        parent[stamp.tobytes()].append(chr(name))
    src.atlas.open_seal(src.BANK)
    table = load_file(src.atlas.TABLE)
    local = defaultdict(list)
    ink = src.pictures().numpy()
    labels = table["labels"]
    for code in np.flatnonzero(labels >= 0):
        local[ink[labels[code]].tobytes()].append(chr(code))
    assert len(local) == 37729
    for tile, k in zip(ink, table["unambiguous"], strict=True):
        names = local[tile.tobytes()]
        assert (ord(names[0]) if len(names) == 1 else -1) == int(k)
    return dict(address=parent, repeat=parent, shared=local, dense=local)


def physical_loop(cells):
    end = [(g.width, g.height, g.rgba) for g in cells[-96:]]
    return next(
        (
            p
            for p in range(4, min(32, len(end) // 3) + 1)
            if end[-3 * p : -2 * p] == end[-2 * p : -p] == end[-p:]
        ),
        0,
    )


def interpret(considered, registry, reports):
    fresh = grade.gen
    labels = targets(registry[TASK])
    groups, other = grade.organize(labels)
    assert {len(g) for g in groups.values()} == {512}
    codec = grade.source.old.native_codec()
    spelling = fresh.tokens.lexicon()
    reading = redraw.FeedbackPen().readout
    physical = banks()
    original = [load_rows(emit.raw(TASK, a, TASK), reports[a]["outputs"][TASK]["file"]) for a in ARMS]
    for i, (q, r, *observed) in enumerate(zip(registry[TASK], labels, *original, strict=True)):
        donor = other[r["id"]]
        out = {}
        for arm, u in zip(ARMS, observed, strict=True):
            assert q["id"] == r["id"] == u["id"]
            reply = u["reply"]
            if arm == "assistant":
                fresh.text.replay("ordinary", codec, q, reply, grade.source.CAP)
                a = dict(
                    id=r["id"],
                    text=reply["text"].strip() if reply["valid_utf8"] else "",
                    stop=reply["stop"],
                    valid=reply["valid_utf8"],
                    lost=0,
                )
                out[arm] = dict(
                    answer=a,
                    grades=grade.translated(r, a, donor),
                    events=dict(actions=len(reply["ids"])),
                )
            else:
                a, z, events, digest = grade.marks(
                    q, reply, reading, physical[arm], spelling, enforce=True
                )
                original_sheet = fresh.record.read(fresh.page(q).page, reply).cells
                assert original_sheet.fingerprint == digest
                period = physical_loop(original_sheet.cells)
                events.update(
                    loop=int(period > 0),
                    loop_ended=int(period > 0 and a["stop"] == "eos" and a["valid"]),
                )
                out[arm] = dict(
                    answer=a,
                    grades=grade.translated(r, a, donor),
                    events=events,
                    ink=digest,
                    period=period,
                )
                out[arm + "_inverse"] = dict(answer=z, grades=grade.translated(r, z, donor))
        entry = dict(
            id=r["id"],
            key=r["key"],
            corpus=r["corpus"],
            direction=r["direction"],
            donor=donor["id"],
            outputs=out,
        )
        considered.append(entry)
        if i % 128 == 127:
            print("read", i + 1, flush=True)
        yield entry


def group_summary(rows):
    mapping = {}
    for name in rows[0]["outputs"]:
        views = [r["outputs"][name] for r in rows]
        events = Counter()
        for x in views:
            events.update(x.get("events", {}))
        scores = {}
        for k in views[0]["grades"]:
            values = [x["grades"][k] for x in views]
            scores[k] = float(np.mean(values)) if k in grade.AVERAGES else int(sum(values))
        mapping[name] = dict(scores=scores, events=dict(events))
    return dict(n=len(rows), arms=mapping)


def describe(x, resampled):
    lo, hi = np.quantile(resampled, [0.025, 0.975], method="linear")
    return dict(
        mean=float(np.mean(x)),
        lo=float(lo),
        hi=float(hi),
        wins=int((x > 0).sum()),
        losses=int((x < 0).sum()),
        ties=int((x == 0).sum()),
    )


def estimates(data, *, n=512, trials=N):
    # Every bootstrap replicate draws a row of paired EN and ZH responses.
    # A whole-pair score is the average over its two sides.
    rng = np.random.Generator(np.random.PCG64(SEED))
    pairs = {}
    scores = {}
    means = {}
    views = {}
    for c in grade.source.CORPORA:
        at = rng.integers(n, size=(trials, n))
        order = None
        for lang in grade.source.LANG:
            label = c + "_" + lang
            rows = [r for r in data if (r["corpus"], r["direction"]) == (c, lang)]
            keys = [r["key"] for r in rows]
            assert len(set(keys)) == len(keys) == n
            if order is None:
                order = keys
            assert keys == order
            views[label] = group_summary(rows)
            names = list(rows[0]["outputs"])
            v = np.array(
                [
                    [r["outputs"][a]["grades"]["ended_chrf"] for a in names]
                    + [
                        r["outputs"][a]["grades"]["ended_wrong"]
                        for a in ("shared", "dense", "address", "repeat", "assistant")
                    ]
                    for r in rows
                ],
                dtype=np.float64,
            )
            assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 + 1e-12
            names = names + [
                a + "_mismatch" for a in ("shared", "dense", "address", "repeat", "assistant")
            ]
            # Keep the high-water mark independent of the total draw count.
            mu = np.concatenate([v[at[j : j + 100]].mean(1) for j in range(0, trials, 100)])
            pairs[label] = dict(zip(names, v.T, strict=True))
            means[label] = dict(zip(names, mu.T, strict=True))
    assert len(data) == 4 * n
    pairs["macro"] = {
        k: np.concatenate(
            [(pairs[c + "_en"][k] + pairs[c + "_zh"][k]) / 2 for c in grade.source.CORPORA]
        )
        for k in names
    }
    means["macro"] = {k: np.mean([m[k] for m in means.values()], axis=0) for k in names}
    assert all(
        abs(
            pairs["macro"][k].mean()
            - np.mean([v["arms"][k]["scores"]["ended_chrf"] for v in views.values()])
        )
        < 1e-12
        for k in ARMS
    )
    for label, x in pairs.items():
        mu = means[label]
        tests = {}
        for arm in ("shared", "dense", "address", "repeat", "assistant"):
            controls = [arm + "_mismatch"]
            if arm in ("shared", "dense"):
                controls += ["address", "repeat", "assistant", "dense" if arm == "shared" else "shared"]
            if arm != "assistant":
                controls += [arm + "_inverse"]
            for other in controls:
                tests[arm + "_minus_" + other] = describe(x[arm] - x[other], mu[arm] - mu[other])
        for a in ("dense", "shared"):
            for b in ("address", "repeat", "dense"):
                if a != b:
                    u, v = a + "_inverse", b + "_inverse"
                    tests[u + "_minus_" + v] = describe(x[u] - x[v], mu[u] - mu[v])
        scores[label] = dict(value={k: float(np.mean(v)) for k, v in x.items()}, differences=tests)
    return dict(groups=views, estimates=scores)


def decision(report, arm):
    groups = report["groups"]
    estimates = report["estimates"]
    global_tests = estimates["macro"]["differences"]
    steps = {
        "positive_vs_" + b: global_tests[arm + "_minus_" + b]["lo"] > 0 for b in ("repeat", "address")
    }
    if arm == "shared":
        steps["shared_minus_dense"] = global_tests["shared_minus_dense"]["lo"] > -0.02
    parity = {}
    for name, g in groups.items():
        r = estimates[name]["differences"]
        here = g["arms"][arm]["scores"]
        steps[name + "_ends"] = here["ended"] >= 0.9 * g["n"]
        steps[name + "_mismatch"] = r[arm + "_minus_" + arm + "_mismatch"]["lo"] > 0.0
        for control in ("repeat", "address"):
            steps[name + "_vs_" + control] = r[arm + "_minus_" + control]["mean"] >= -0.02
        parity[name] = r[arm + "_minus_assistant"]["lo"] > -0.02
    return dict(
        conditions=steps,
        passed=all(steps.values()),
        text=parity,
        text_parity=all(steps.values()) and all(parity.values()),
    )


def main(pin):
    started = perf_counter()
    cg = src.bounds(8, False)
    if RESULT.exists() or LEDGER.exists():
        raise FileExistsError("Preserve the first assessment")
    registry, reports = emit.check(TASK, pin)
    rows = []
    log = save_rows(LEDGER, interpret(rows, registry, reports))
    stats = estimates(rows)
    gate = {a: decision(stats, a) for a in ("shared", "dense")}
    cost = src.receipt(cg, started)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        RESULT,
        dict(
            code=sha(__file__),
            file=log,
            source=pin,
            seed=SEED,
            trials=N,
            n=len(rows),
            **stats,
            decision=gate,
            cost=cost,
        ),
    )
    print("terminal", sha(RESULT), gate["shared"]["passed"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
