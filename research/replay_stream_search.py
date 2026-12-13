"""CPU replay from publisher images through portable streams. No stored crops as model inputs."""

from __future__ import annotations
from hashlib import sha256
from collections import Counter, defaultdict
from time import perf_counter
import sys
import numpy as np

from radial import stream_search as app
from research.stream_exam_kit import save_rows
from research.stream_legend import sha, read, write
from research import emit_stream_concordance as emit
from research import stream_concordance_sources as src

LOG = src.ROOT / "serving.jsonl.gz"
DOC = src.PUB / "serving.json"
PIN = "8f8944092995531062a7a52ffdffa0c1f1dc27c917eadcce90af19beb090e887"
TEST = "test"


def latency(steps):
    return dict(
        calls=len(steps),
        seconds=sum(steps),
        median=float(np.median(steps)),
        p95=float(np.quantile(steps, 0.95)),
    )


def main(pin):
    start = perf_counter()
    cg = src.cpu()
    assert pin == PIN and pin == sha(emit.FREEZE) and not LOG.exists() and not DOC.exists()
    archive = read(emit.FREEZE)["cases"][TEST]
    data = emit.load_inputs(TEST)
    z, items, questions = data
    values = emit.read_scores(TEST, data, archive)
    rows = list(emit.load_rows(src.file(TEST, "emissions.jsonl.gz"), archive["output"]))
    assert sha(src.PUB / "verification.json") == app.VALIDATED
    keys = src.records(TEST, z, "keys")
    d = perf_counter()
    engine = app.Finder.load()
    joint = app.native()
    load = perf_counter() - d
    groups = defaultdict(list)
    for case in questions:
        groups[case["page"]].append(case)

    def original():
        for meta, blob, _ in src.material.examples(src.old.INVENTORY, TEST):
            t = perf_counter()
            sheet = engine.read(blob)
            delay = perf_counter() - t
            n = meta["row"]
            assert sheet.glyphs.fingerprint == items[n]["hash"]
            assert [g.digest for g in sheet.glyphs.cells] == items[n]["pixels"]
            yield n, sheet.glyphs, delay

    # Keep donor pixels, avoiding a second copy of every page and detector state.
    required = defaultdict(set)
    for case in questions:
        if case["other"] is not None:
            required[case["donor"]].add(case["location"])
    donors = {}
    pages = []
    for n, folio, t in original():
        pages.append(t)
        for j in required[n]:
            donors[n, j] = folio.cells[j]
    reports = []
    timings = defaultdict(list)
    counters = Counter()
    largest = 0
    for pos, (n, folio, t) in enumerate(original()):
        counters["pages"] += 1
        counters["positions"] += len(folio)
        now = perf_counter()
        sheet = engine.prepare(folio)
        timings["prepare"].append(perf_counter() - now)
        for step, mode in enumerate(src.MODES):
            q = [case for case in groups[n] if case[mode] is not None]
            counters["missing_" + mode] += len(groups[n]) - len(q)
            if not q:
                continue
            cues = [
                engine.typed(keys[r["id"]]["term"])
                if mode == "print"
                else donors[r["donor"], r["location"]]
                for r in q
            ]
            start_batch = perf_counter()
            responses = engine.batch(sheet, cues, mode)
            timings["batch_" + mode].append(perf_counter() - start_batch)
            for j, (r, cue, out) in enumerate(zip(q, cues, responses, strict=True)):
                k = r["id"]
                old = rows[2 * k + step]
                assert old["id"] == k and old["mode"] == mode
                ref = old["answers"][out.arm]
                diff = float(np.abs(values[k, mode][out.arm] - np.array(out.logits)).max())
                largest = max(largest, diff)
                success = (
                    tuple(ref["positions"]) == out.positions and ref["pixels"] == out.answer.fingerprint
                )
                counters[mode] += 1
                counters[mode + "_exact"] += success
                counters["emitted"] += len(out.answer)
                wire = app.dumps(joint.encode(out.answer))
                original_pixels = joint.read(app.loads(wire, joint)).cells.strip_labels()
                assert original_pixels == folio.take(out.positions).strip_labels()
                counters["streams"] += 1
                counters["empty"] += int(not len(out.answer))
                if j == 0:
                    now = perf_counter()
                    single = engine(sheet, cue if mode == "other" else keys[k]["term"])
                    timings["first_" + mode].append(perf_counter() - now)
                    counters["single"] += 1
                    counters["single_exact"] += (
                        single.positions == tuple(ref["positions"])
                        and single.answer.fingerprint == ref["pixels"]
                    )
                reports.append(
                    dict(
                        id=k,
                        mode=mode,
                        exact=success,
                        drift=diff,
                        result=out.trace(),
                        wire=sha256(wire).hexdigest(),
                    )
                )
        if (pos + 1) % 16 == 0:
            print(pos + 1, dict(counters), flush=True)
    assert counters["pages"] == len(pages) and all(
        counters[m] + counters["missing_" + m] == len(questions) for m in src.MODES
    )
    rows_sha = save_rows(LOG, reports)
    write(
        DOC,
        dict(
            release=pin,
            cli=sha("radial/stream_search.py"),
            script=sha(__file__),
            rows=rows_sha,
            counters=dict(counters),
            worst=largest,
            load=load,
            times=dict(scan=latency(pages), **{k: latency(v) for k, v in timings.items()}),
            bytes_added=sum((src.ROOT / (k + ".safetensors")).stat().st_size for k in app.LEARNED),
            cost=src.receipt(cg, start),
        ),
    )
    print(sha(DOC), dict(counters), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
