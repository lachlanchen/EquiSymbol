"""Two complete tables per source with live single-request CPU decoding.

Check all four interventions and every row, including unsuccessful answers.
The locked grades remain those of the reference GPU run.
"""

from collections import Counter
import gc
from hashlib import sha256
from statistics import median
import sys
from time import perf_counter

from radial.stream_exchange import dumps, loads
from radial import stream_routed_writer as serve
from research import emit_stream_match_router as run
from research import prepare_stream_visual_match as panel
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write

PANEL = run.PUB / "result.json"
REVIEW = run.PUB / "verification.json"
CHANNELS = ("direct", "int8")


def sources(expected):
    if not __debug__ or sha(REVIEW) != expected:
        raise ValueError("Bind the independent archive check")
    cert = read(REVIEW)
    assert cert["result"] == sha(PANEL)
    board = read(PANEL)
    assert board["freeze"] == cert["freeze"] and board["decision"]["eligible"]
    whole, _, src = run.frozen(cert["freeze"])
    assert sha(run.LOCAL / "scores.jsonl.gz") == board["ledger"]
    g, order = run.prior.library(src)
    rows = run.load_rows(panel.CASES, src["prompts"])
    tables = list(run.load_rows(panel.TABLES, src["tables"]))
    archive = run.load_rows(run.file("pairs", "router"), whole["outputs"]["pairs"]["router"]["sha256"])
    cases = []
    counts = Counter()
    for i, (query, old) in enumerate(zip(rows, archive, strict=True)):
        t = tables[i // 32]
        assert old["id"] == query["id"] == i
        if counts[t["cohort"]] >= 64:
            continue
        counts[t["cohort"]] += 1
        key = t["rows"][(i % 32) // 4][0]
        target = next(b for a, b in query["pairs"] if a == key)
        cases.append((t["cohort"], run.prior.compose(query), g[order[target]], old))
    assert len(counts) == 6 and set(counts.values()) == {64}
    return lambda addr: g[order[addr]], cases


def rehearse(basis, fetch, cases):
    compact = basis == "int8"
    t = perf_counter()
    assistant, card = serve.Model.load(
        serve.HERE / (serve.CARD if compact else serve.AGENT),
        expected=serve.INT8 if compact else serve.NATIVE,
        basis=basis,
        device="cpu",
        books=True,
        with_shelf=False,
    )
    doc = []
    changes = Counter()
    cohorts = {}
    try:
        writer = serve.RoutedWriter.attach(assistant, card)
        joint = writer.joint
        restore = perf_counter() - t
        for i, (source, message, target, original) in enumerate(cases):
            page, question = [
                m.render(joint.alphabet.spelling, fetch) for m in (message.page, message.user)
            ]
            before = perf_counter()
            answer = writer(page, question)
            wall = perf_counter() - before
            assert answer.occurrences == message.bind(joint.alphabet.encode).positions
            output = answer.visual
            exported = dumps(joint.encode(output))
            assert joint.read(loads(exported, joint)).cells.fingerprint == output.fingerprint
            obs = answer.matches
            assert len(obs) == 17 and all(
                a["strongest"] is None or 0 <= a["strongest"] < j for j, a in enumerate(obs)
            )
            actions = list(answer.result.actions)
            assert output.fingerprint == answer.result.visual.fingerprint
            same = actions == original["actions"] and answer.result.stop == original["stop"]
            c = cohorts.setdefault(source, Counter())
            held = message.bind(joint.alphabet.encode)
            index = held.objects.index(
                next(idx for idx in held.objects if fetch(idx).digest == target.digest)
            )
            from radial.stream_codec import V, END

            success = (
                len(output) == 1
                and answer.result.stop == "eos"
                and output.cells[0].digest == target.digest
            )
            assert success == (actions == [V + index, END])
            prior = original["actions"] == [V + index, END]
            c.update(n=1, equal=int(same), success=int(success), reference=int(prior))
            changes.update(gained=int(success and not prior), lost=int(prior and not success))
            doc.append(
                dict(
                    id=original["id"],
                    source=source,
                    input=page.fingerprint,
                    question=question.fingerprint,
                    target=target.digest,
                    output=output.fingerprint,
                    eqg=sha256(exported).hexdigest(),
                    actions=actions,
                    stop=answer.result.stop,
                    seconds=wall,
                    agrees=same,
                    correct=success,
                    reference=prior,
                    weight_error=abs(obs[-1]["brush"] - original["attention"]["brush"]),
                )
            )
            if i % 64 == 63:
                print(basis, i + 1, round(perf_counter() - t, 2), flush=True)
    finally:
        assistant.close()
    assert len(doc) == 384
    details = run.LOCAL / f"served-{basis}.jsonl.gz"
    duration = sorted(z["seconds"] for z in doc)
    return dict(
        restore=restore,
        median=median(duration),
        p95=duration[int(0.95 * len(duration))],
        records=run.save_rows(details, doc),
        scores=cohorts,
        transitions=changes,
        n=len(doc),
        equal=sum(z["agrees"] for z in doc),
        max_brush_delta=max(z["weight_error"] for z in doc),
    )


def main(expected):
    t = perf_counter()
    root = cpu()
    out = run.PUB / "cpu.json"
    assert not out.exists()
    bind = {
        p: sha(p)
        for p in [
            "radial/stream_routed_writer.py",
            "radial/stream_match_aligned.py",
            "radial/stream_visual_match.py",
            "radial/stream_match_router.py",
            "radial/stream_mixed_writer.py",
            "radial/stream_compact_words.py",
            "research/replay_stream_routed.py",
        ]
    }
    fetch, cases = sources(expected)
    methods = {}
    for name in CHANNELS:
        methods[name] = rehearse(name, fetch, cases)
        gc.collect()
    assert bind == {p: sha(p) for p in bind} and sha(REVIEW) == expected
    write(
        out,
        dict(
            bindings=bind,
            reference=expected,
            base=serve.NATIVE,
            packed=serve.INT8,
            visual=serve.VISUAL,
            gate=serve.ROUTER,
            stem=serve.STEM,
            methods=methods,
            cost=receipt(root, t),
        ),
    )
    print(sha(out), {k: v["equal"] for k, v in methods.items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
