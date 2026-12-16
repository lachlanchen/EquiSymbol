"""Reinterpret frozen pictures. Never select new actions, edit the pixels, or call the writer."""

from collections import Counter
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch

from equisymbol import spell
from research.glyph_law import emit, translations as base
from research.glyph_law.spell import compile as maker, verify
from research.glyph_law.student import emit as compact, translations as more
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows

SEED = 8126006
TRIALS = 10000
MODES = ("learned", "compiled", "compatible", "unique")


def inputs(version, pin):
    if version == "original":
        task = base.TASK
        result, ledger, module, n, arms = base.RESULT, base.LEDGER, emit, 512, ("shared", "dense")
    elif version == "additional":
        task = compact.EXTRA
        result, ledger = more.location(task)
        module, n, arms = compact, 112, ("shared",)
    else:
        raise ValueError(version)
    if not pin or sha(result) != pin:
        raise ValueError("Original score seal required")
    d = read(result)
    requests, old = module.check(task, d["source"])
    prompts = requests[task]
    assert len(prompts) == d["n"] == 4 * n
    labels = more.labels_for(task, prompts)
    _, donors = base.grade.organize(labels)
    flows = [load_rows(module.raw(task, k, task), old[k]["outputs"][task]["file"]) for k in arms]
    return arms, n, zip(prompts, labels, load_rows(ledger, d["file"]), *flows, strict=True), donors


def cells(program, source, labels, book, total):
    visual = program.cells.cells
    original = []
    rendered = []
    pos = 0
    r = base.grade.gen.record
    for action in program.decisions.events:
        if action.verb == r.DRAW:
            assert r.read_bytes(visual[pos]) == action.ink
            g = book.stamp(action.ink)
            assert g.origin == "draw" and g.compatible in g.candidates
            original.append(action.ink)
            rendered.append(g)
            total["draws"] += 1
            total["ambiguous"] += int(g.unique is None)
            total["restricted"] += int(g.learned != g.compatible)
            pos += 1
        elif action.verb == r.LIFT:
            for j in range(action.begin, action.end + 1):
                glyph = visual[pos]
                assert source.positions[j] == glyph
                name = labels.known(glyph)
                rendered.append(spell.Reading((name,), name, name, "copy") if name else spell.COPY)
                pos += 1
                total["copies"] += 1
                total["unrecognized"] += int(not name)
    assert len(program.cells) == pos
    return spell.Strip(tuple(rendered)), original


def replay_cli(program, expected):
    from equisymbol.continuation import History
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from contextlib import redirect_stdout
    from io import StringIO
    import json
    from radial.stream_written_page import boundary

    history = History(program.cells, tuple(boundary(program.parts)["events"]))
    with TemporaryDirectory() as tmp:
        for name, raw in history.files().items():
            (Path(tmp) / name).write_bytes(raw)
        for policy in spell.MODES:
            with redirect_stdout(StringIO()) as out:
                spell.main([tmp, "--mode", policy])
            assert json.loads(out.getvalue()) == json.loads(json.dumps(expected.report(policy)))


def interpret(data, donors, arms, lookup, batch, measures, records):
    fresh = base.grade.gen
    alphabet = fresh.tokens.lexicon()
    for i, (q, r, old, *files) in enumerate(data):
        donor = donors[r["id"]]
        assert old["id"] == q["id"] == r["id"] and old["donor"] == donor["id"]
        item = dict(key=r["key"], corpus=r["corpus"], direction=r["direction"], arms={})
        page = fresh.page(q).page
        for arm, packet in zip(arms, files, strict=True):
            before = old["outputs"][arm]
            program = fresh.record.read(page, packet["reply"])
            assert program.cells.fingerprint == before["ink"] and packet["id"] == q["id"]
            counts = measures[arm]
            view, stamps = cells(program, page, alphabet, lookup, counts)
            if i == 0:
                replay_cli(program, view)
                counts["cli_modes"] = len(spell.MODES)
            if arm == "shared" and stamps and len(batch) < 64:
                batch.append(stamps)
            a = before["answer"]
            counts["replies"] += 1
            words = dict(
                learned=a["text"],
                compiled=view.text("learned").strip(),
                compatible=view.text().strip(),
                unique=view.text("unique").strip(),
            )
            counts["different"] += int(words["compiled"] != words["learned"])
            counts["renamed"] += int(words["compatible"] != words["learned"])
            assert words["unique"] == old["outputs"][arm + "_inverse"]["answer"]["text"]
            scores = {}
            for name, s in words.items():
                y = base.grade.translated(r, dict(a, text=s), donor)
                if name == "learned":
                    assert y == before["grades"]
                scores[name] = y["ended_chrf"]
            item["arms"][arm] = scores
        records.append(item)
        yield item
        if i % 512 == 511:
            print("scored", i + 1, flush=True)


@torch.inference_mode()
def timing(batch, lookup):
    assert len(batch) == 64
    start = perf_counter()
    model = maker.projection()
    init = perf_counter() - start
    indices = [
        torch.frombuffer(bytearray(b"".join(k)), dtype=torch.uint8).reshape(-1, 16, 16) for k in batch
    ]

    def live():
        return [maker.scalar.letters(model.interpret(tile)[0].tolist()) for tile in indices]

    def table():
        return ["".join(lookup.stamp(t).learned for t in tiles) for tiles in batch]

    one, two = live(), table()
    t = [[], []]
    for i in range(5):
        for j in (i % 2, 1 - i % 2):
            fn = (live, table)[j]
            start = perf_counter()
            result = fn()
            t[j].append(perf_counter() - start)
            assert result == (one, two)[j]
    return dict(
        net=t[0],
        table=t[1],
        network_restore_seconds=init,
        medians=list(map(median, t)),
        stamps=sum(map(len, batch)),
        mismatches=sum(a != b for a, b in zip(one, two, strict=True)),
    )


def comparisons(rows, arm, n, trials=TRIALS):
    rng = np.random.Generator(np.random.PCG64(SEED))
    clusters = []
    draws = []

    def report(a, b):
        changes = {}
        for j, method in enumerate(MODES[1:], start=1):
            changes[method + "_minus_learned"] = base.describe(a[:, j] - a[:, 0], b[:, j] - b[:, 0])
        return dict(
            n=len(a), scores=dict(zip(MODES, a.mean(axis=0).tolist(), strict=True)), effects=changes
        )

    groups = {}
    for corpus in ("opus", "flores"):
        indices = rng.integers(n, size=(trials, n))
        order = None
        pair = []
        for language in ("en", "zh"):
            subset = [r for r in rows if (r["corpus"], r["direction"]) == (corpus, language)]
            keys = [r["key"] for r in subset]
            if order is None:
                order = keys
            assert keys == order and len(set(keys)) == len(keys) == n
            matrix = np.array([[r["arms"][arm][k] for k in MODES] for r in subset], dtype=float)
            assert np.isfinite(matrix).all()
            means = np.stack([v[indices].mean(axis=1) for v in matrix.T], axis=-1)
            groups[corpus + "_" + language] = report(matrix, means)
            pair.append(matrix)
            draws.append(means)
        clusters.append(sum(pair) / 2)
    groups["macro"] = report(np.concatenate(clusters), sum(draws) / 4)
    return groups


def main(version, audit, reference):
    started = perf_counter()
    cg = maker.data.bounds(8, False)
    if not audit or sha(verify.DEST) != audit:
        raise ValueError("External interpreter verification digest required")
    evidence = read(verify.DEST)
    assert sha(verify.__file__) == evidence["code"] and sha(spell.__file__) == evidence["speller"]
    verify.load(evidence["compiled"])
    out = maker.PUBLIC / (version + ".json")
    if version not in ("original", "additional") or out.exists():
        raise ValueError("Expected a fresh signed cohort")
    arms, n, data, donors = inputs(version, reference)
    start = perf_counter()
    book = spell.speller()
    init = perf_counter() - start
    records = []
    counts = {a: Counter() for a in arms}
    samples = []
    local = maker.data.LOCAL / "spell" / (version + ".jsonl.gz")
    digest = save_rows(local, interpret(data, donors, arms, book, samples, counts, records))
    latency = timing(samples, book)
    stats = {a: comparisons(records, a, n) for a in arms}
    cost = maker.data.receipt(cg, started)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        out,
        dict(
            code=sha(__file__),
            audit=audit,
            source=reference,
            n=len(records),
            ledger=digest,
            stats=stats,
            counts=counts,
            latency=latency,
            table_restore=init,
            seed=SEED,
            trials=TRIALS,
            cost=cost,
        ),
    )
    print("terminal", sha(out), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
