"""Compare full visual paths with the original short paths, with no edits to either."""

from collections import Counter
import sys
from time import perf_counter
import numpy as np

from research.glyph_law.length import emit as e
from research.glyph_law import translations as base
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows

grade = base.grade
SEED = 8126005
N = 10000
LEDGER = e.LOCAL / "scored.jsonl.gz"
OUTPUT = e.PUBLIC / "result.json"


def consistent(a, b, old=192, cap=384):
    # Equality includes all recorded scores, tie diagnostics, positions and emitted bytes.
    earlier = a.decisions.events
    later = b.decisions.events
    if len(earlier) > old or len(later) > cap:
        raise ValueError("Overlength trace")
    if a.stop != "limit":
        return a == b
    return (
        len(earlier) == old
        and len(later) > old
        and (b.stop != "limit" or len(later) == cap)
        and earlier == later[:old]
        and a.cells.cells == b.cells.cells[: len(a.cells)]
    )


def inspect(query, answer, reader, bank, lex):
    # Original independent physical inverse and learned interpretation. Only the cap changes.
    raw = grade.reader.inspect(answer, reader, lex.known)
    assert raw["cells"] == len(answer.cells) and raw["hash"] == answer.cells.fingerprint
    assert raw["actions"] <= e.CAP and (raw["stop"] != "limit" or raw["actions"] == e.CAP)
    c = Counter()
    literal = grade.render.match(raw, answer, bank, c, require=True)
    loop = base.physical_loop(answer.cells.cells)
    c.update(
        actions=raw["actions"],
        cells=raw["cells"],
        lifted=raw["lifted"],
        loop=int(bool(loop)),
        loop_ended=int(bool(loop) and raw["stop"] == "eos" and raw["valid"]),
        unresolved=literal["low"] + len(raw["positions"]),
    )

    def result(body):
        return grade.exam.converted(dict(uid=query["id"], answer=body))

    return result(raw), result(literal), dict(c), loop


def measure(freeze, entries):
    prompts, initial, expanded = e.check(freeze)
    prior = read(base.RESULT)
    assert prior["code"] == sha(base.__file__) and prior["source"] == e.ORIGINAL
    refs = base.targets(prompts)
    groups, others = grade.organize(refs)
    assert {len(g) for g in groups.values()} == {512}
    old = load_rows(base.LEDGER, prior["file"])
    before = [
        load_rows(e.saved.raw(e.TASK, k, e.TASK), initial[k]["outputs"][e.TASK]["file"]) for k in e.ARMS
    ]
    after = [load_rows(e.files(k)[1], expanded[k]["file"]) for k in e.ARMS]
    reader = base.redraw.FeedbackPen().readout
    bank, lex = base.banks(), grade.gen.tokens.lexicon()
    for i, (q, r, u, *arms) in enumerate(zip(prompts, refs, old, *before, *after, strict=True)):
        assert q["id"] == r["id"] == u["id"] and all(pkt["id"] == u["id"] for pkt in arms)
        page = grade.gen.page(q).page
        donor = others[u["id"]]
        assert u["donor"] == donor["id"]
        result = {k: u[k] for k in ("id", "key", "corpus", "direction", "donor")}
        output = {}
        for j, arm in enumerate(e.ARMS):
            parent = arms[j]["reply"]
            ext = arms[j + len(e.ARMS)]["reply"]
            first, second = [grade.gen.record.read(page, pkt) for pkt in (parent, ext)]
            assert grade.gen.record.write(page, second) == ext
            if not consistent(first, second):
                raise ValueError(f"Changed original path at {arm}, row {i}")
            prev = u["outputs"][arm]
            assert first.cells.fingerprint == prev["ink"] and prev["period"] == base.physical_loop(
                first.cells.cells
            )
            if first.stop == "limit":
                a, z, c, loop = inspect(q, second, reader, bank[arm], lex)
                now = dict(
                    answer=a,
                    grades=grade.translated(r, a, donor),
                    events=c,
                    period=loop,
                    ink=second.cells.fingerprint,
                )
                inv = dict(answer=z, grades=grade.translated(r, z, donor))
            else:
                now = prev
                inv = u["outputs"][arm + "_inverse"]
            output[arm] = now
            output[arm + "_inverse"] = inv
            output[arm + "_before"] = prev
            output[arm + "_guard"] = prev if prev["period"] else now
        result.update(outputs=output)
        entries.append(result)
        if i % 256 == 255:
            print("checked", i + 1, flush=True)
        yield result


def describe(a, b, u, v):
    return base.describe(a - b, u - v)


def estimates(rows, *, trials=N, n=512):
    rng = np.random.Generator(np.random.PCG64(SEED))
    groups = {}
    bank = {}
    names = list(rows[0]["outputs"])
    for corpus in grade.source.CORPORA:
        ids = rng.integers(n, size=(trials, n))
        freq = np.zeros((trials, n))
        np.add.at(freq, (np.arange(trials)[:, None], ids), 1 / n)
        order = None
        for lang in grade.source.LANG:
            label = corpus + "_" + lang
            here = [u for u in rows if label == u["corpus"] + "_" + u["direction"]]
            keys = [u["key"] for u in here]
            assert len(here) == len(set(keys)) == n
            if order is None:
                order = keys
            assert order == keys
            groups[label] = base.group_summary(here)
            x = {
                arm: np.array([r["outputs"][arm]["grades"]["ended_chrf"] for r in here]) for arm in names
            }
            for arm in e.ARMS:
                x[arm + "_mismatch"] = np.array(
                    [r["outputs"][arm]["grades"]["ended_wrong"] for r in here]
                )
            menu = list(x)
            samples = freq @ np.stack(list(x.values()), axis=1)
            bank[label] = (x, dict(zip(menu, samples.T, strict=True)))
    assert len(bank) == 4
    values = {
        k: np.concatenate(
            [(bank[c + "_en"][0][k] + bank[c + "_zh"][0][k]) / 2 for c in grade.source.CORPORA]
        )
        for k in menu
    }
    means = {k: sum(b[1][k] for b in bank.values()) / 4 for k in menu}
    bank["macro"] = (values, means)
    all_scores = {}
    for label, (x, mu) in bank.items():
        tests = {}
        for a in e.ARMS:
            rivals = [a + s for s in ("_mismatch", "_before", "_inverse", "_guard")]
            if a in ("shared", "dense"):
                rivals += [k for k in e.ARMS if k != a]
            for b in rivals:
                tests[a + "_minus_" + b] = describe(x[a], x[b], mu[a], mu[b])
        all_scores[label] = dict(value={k: float(v.mean()) for k, v in x.items()}, differences=tests)
    return dict(groups=groups, estimates=all_scores)


def transitions(rows):
    def stats(arm, lang, loop):
        subset = [
            r["outputs"][arm]
            for r in rows
            if r["direction"] == lang
            and r["outputs"][arm + "_before"]["answer"]["stop"] == "cap"
            and bool(r["outputs"][arm + "_before"]["period"]) == loop
        ]
        completed = [r for r in subset if r["grades"]["ended"]]

        def value(k):
            return float(np.mean([u["grades"][k] for u in completed])) if completed else None

        return dict(
            n=len(subset),
            ended=len(completed),
            loop_ended=sum(bool(u["period"]) for u in completed),
            chrf=value("ended_chrf"),
            mismatch=value("ended_wrong"),
            actions=sum(r["events"]["actions"] for r in subset),
            continued_loops=sum(bool(r["period"]) for r in subset),
        )

    return {
        a: {
            lang: {("loop" if flag else "other"): stats(a, lang, flag) for flag in (True, False)}
            for lang in grade.source.LANG
        }
        for a in e.ARMS
    }


def decision(stats):
    e0 = stats["estimates"]
    main = e0["macro"]["differences"]
    gate = {"longer": main["shared_minus_shared_before"]["lo"] > 0}
    controls = {b: main["shared_minus_" + b]["lo"] > 0 for b in ("repeat", "address")}
    controls["shared_dense"] = main["shared_minus_dense"]["lo"] > -0.02
    for label, g in stats["groups"].items():
        gap = e0[label]["differences"]
        gate[label + "_ends"] = g["arms"]["shared"]["scores"]["ended"] >= 0.9 * g["n"]
        gate[label + "_effect"] = gap["shared_minus_shared_before"]["mean"] >= -0.02
        controls[label + "_ends"] = gate[label + "_ends"]
        controls[label + "_mismatch"] = gap["shared_minus_shared_mismatch"]["lo"] > 0
        for b in ("repeat", "address"):
            controls[label + "_vs_" + b] = gap["shared_minus_" + b]["mean"] >= -0.02
    return dict(
        longer=gate, passed=all(gate.values()), visual=controls, visual_passed=all(controls.values())
    )


def main(freeze):
    start = perf_counter()
    cg = e.saved.src.bounds(8, False)
    if OUTPUT.exists() or LEDGER.exists():
        raise FileExistsError("Assessment already started")
    records = []
    generated = save_rows(LEDGER, measure(freeze, records))
    stats = estimates(records)
    before = read(base.RESULT)
    for label, score in stats["estimates"].items():
        for arm in e.ARMS:
            assert (
                abs(score["value"][arm + "_before"] - before["estimates"][label]["value"][arm]) < 1e-12
            )
    result = decision(stats)
    cost = e.saved.src.receipt(cg, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        OUTPUT,
        dict(
            source=freeze,
            prior=e.ASSESSMENT,
            code=sha(__file__),
            file=generated,
            n=len(records),
            reproduced=len(records) * len(e.ARMS),
            transitions=transitions(records),
            seed=SEED,
            trials=N,
            **stats,
            decision=result,
            cost=cost,
        ),
    )
    print("terminal", sha(OUTPUT), result["passed"], result["visual_passed"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
