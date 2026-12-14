"""Compare every portable reader decision with the frozen shifted answers."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import tempfile
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from radial import build_pocket as build
from radial import stream_glance_cpu as native
from research import verify_stream_glance as original
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows
from research.stream_legend import sha, read, write

run = original.run
HOME = run.extra.PUBLIC / "offline"
DRIVER = Path("research/pocket_node.mjs")
SITE = Path("docs/reader.html")
PLAN = "bfa3297680d41bd60bb87a69342fc6708ceddf0d20913768d5b99f79e9165a07"
BROWSER = "e537e0606a2fa74638e4ae59d0430fa267c395afdc1583ef9e1130815a15447c"
CPU = "8935d06efcdfe03b9bec38d2af743fe3b2274f1220c92a39a08f3d83da585042"


def bindings(answers, grade):
    assert __debug__ and sha(HOME / "protocol.md") == PLAN and sha(HOME / "browser.json") == BROWSER
    report = read(HOME / "browser.json")
    signed = report["release"]
    assert signed["fit"] == build.FIT and signed["sha256"] == sha(SITE)
    assert all(sha(path) == signature for path, signature in signed["source"].items())
    assert all(sha(HOME / name) == signature for name, signature in report["screenshots"].items())
    assert sha(original.REPLAY) == CPU and read(original.REPLAY)["same_all"]
    return dict(
        references=original.bindings(grade, answers),
        website=sha(SITE),
        browser=BROWSER,
        protocol=PLAN,
        cpu=CPU,
        node=sha(DRIVER),
        checker=sha(Path(__file__)),
        reference=sha("research/verify_stream_glance.py"),
    )


def unpacked(model, fmt):
    # Independently quantize in the original (unpacked) tensor layout.
    if fmt == "f32":
        return native.packed(model)
    if fmt == "f16":
        return native.packed(model).astype("<f2").astype("<f4")
    assert fmt == "i8"
    copy = {}
    for name, m in model.items():
        if name.endswith(".weight") and name != "field.special.weight" and m.ndim == 2:
            peak = np.max(np.abs(m), axis=1, keepdims=True)
            scale = np.where(peak > 0, peak / np.float32(127), np.float32(1))
            m = np.rint(m / scale).astype("i1") * scale
        copy[name] = m
    return native.packed(copy)


@contextmanager
def reader(bundle, expected):
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        path = home / "driver.mjs"
        net = home / "pack.json"
        path.write_bytes((build.HOME / "core.js").read_bytes() + b"\n" + DRIVER.read_bytes())
        net.write_text(json.dumps(bundle, separators=(",", ":")))
        with subprocess.Popen(
            ["node", "--max-old-space-size=512", str(path), str(net)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as worker:
            try:
                assert worker.stdout.read(32).hex() == expected
                yield worker
                worker.stdin.close()
                assert worker.stdout.read(1) == b"" and worker.wait(timeout=15) == 0
            finally:
                if worker.poll() is None:
                    worker.terminate()


def ask(worker, obs):
    n, q, k = len(obs.index), obs.query, len(obs.pictures)
    ink = np.rint(255 * obs.pictures).astype("u1")
    assert np.array_equal(native.LEVELS[ink], obs.pictures)
    t = perf_counter()
    worker.stdin.write(struct.pack("<III", q, n, k))
    worker.stdin.write(obs.index.astype("<i4", copy=False).tobytes())
    worker.stdin.write(ink.tobytes())
    worker.stdin.flush()
    prob, other, ms = struct.unpack("<3d", worker.stdout.read(24))
    address = worker.stdout.read(288)
    geom = worker.stdout.read(n * 18 * 4)
    assert geom == obs.margins.tobytes()
    data = worker.stdout.read((n - q) * 96 * 4)
    scores = np.frombuffer(data, dtype="<f4").reshape(n - q, 96)
    assert 0 <= other <= prob <= 1 and ms > 0
    return scores, address, (prob, other), ms, perf_counter() - t


def check_case(worker, obs, expected, page, old, ref):
    scores, address, prob, ms, elapsed = ask(worker, obs)
    enclosure = original.difference(scores, expected)
    choice = native.decode(scores, page)
    assert choice.coordinate == address
    assert max(abs(choice.probability - prob[0]), abs((choice.alternative or 0) - prob[1])) < 2e-6
    alt, same = original.transform(choice, old, page, ref)
    assert same or not enclosure["certified"]
    output = dict(
        **enclosure,
        address=same,
        rgba=ref == choice.pictures,
        selected=[choice.start, choice.stop],
        picture=alt["sha256"],
        coordinate=build.digest(address),
        matrix=build.digest(scores.tobytes()),
        mass_error=max(
            abs(old[key] - v) for key, v in zip(("probability", "runner_up"), prob, strict=True)
        ),
        probability=prob[0],
        network=ms / 1000,
        output=elapsed,
    )
    return alt, output


def replay(net, process, source, joint):
    entries = iter(source)
    rows = defaultdict(list)
    changes = set()
    checks = []
    with (run.NEW / "shift.logits").open("rb") as f, ZipFile(run.NEW / "answers.zip") as z:
        for section in run.SECTIONS:
            for base, q, p in run.roster(section, joint):
                record = deepcopy(next(entries))
                assert {k: record[k] for k in base} == base
                rows[section].append(record)
                if not run.scheduled(record):
                    assert section == "transfer" and not record["arms"]
                    continue
                expected = original.reference(f, len(p), record["scores"]["shift"])
                old = record["arms"]["shift"]
                ref = original.grade.picture(z.read(old["rgba"]))
                t = perf_counter()
                obs = net.observe(q, p)
                observe = perf_counter() - t
                alt, test = check_case(process, obs, expected, p, old, ref)
                if not test["address"]:
                    changes.add(section)
                record["arms"]["shift"] = alt
                checks.append(
                    dict(
                        section=section,
                        index=record["index"],
                        cells=len(p) + len(q),
                        distinct=len(obs.pictures),
                        observe=observe,
                        **test,
                    )
                )
                if len(checks) % 512 == 0:
                    print(section, len(checks), flush=True)
        assert next(entries, None) is None and not f.read(1)
    return rows, changes, checks


def report(rows):
    base = original.reports(rows)
    ms = [r["network"] * 1e3 for r in rows]
    return dict(
        **base,
        median_ms=statistics.median(ms),
        p95_ms=float(np.percentile(ms, 95)),
        previous_correct=sum(r["old_exact"] for r in rows),
        correct=sum(r["cpu_exact"] for r in rows),
    )


def main(fmt, tape, score):
    cg = cpu()
    start = perf_counter()
    assert fmt in build.FORMATS
    dest = HOME / f"{fmt}.json"
    log = HOME / f"{fmt}.jsonl.gz"
    assert not dest.exists() and not log.exists()
    bound = bindings(tape, score)
    model = build.state()
    state = unpacked(model, fmt)
    bundle = build.assets(build.compile_engine(), model, fmt)
    artifact = build.page(bundle)
    if fmt == "f32":
        assert artifact == SITE.read_bytes()
    data, m = run.authenticated(tape)
    assert m["bindings"]["terminals"]["fits"]["shift"] == build.FIT
    _, joint = run.lexicon()
    net = native.Reader(model)
    with reader(bundle, build.digest(state.tobytes())) as proc:
        rows, changed, checks = replay(net, proc, data, joint)
    assert len(checks) == m["counts"]["shift"] == 5631
    assert bindings(tape, score) == bound
    original.regrade(rows, changed, checks, joint)
    sections = {sec: report([row for row in checks if row["section"] == sec]) for sec in run.SECTIONS}
    all_inputs = report(checks)
    assert all_inputs["logits"] == read(original.REPLAY)["all_inputs"]["logits"]
    manifest = {k: v for k, v in bundle.items() if k not in ("kernel", "data", "regions")}
    manifest.update(
        file_bytes=len(artifact),
        file_sha256=build.digest(artifact),
        unpacked_bytes=state.nbytes,
        unpacked=build.digest(state.tobytes()),
        node=subprocess.check_output(["node", "--version"], text=True).strip(),
    )
    save_rows(log, checks)
    budget = receipt(cg, start)
    assert budget["swap_bytes"] == 0 and budget["seconds"] < 3600
    write(
        dest,
        dict(
            model=manifest,
            bindings=bound,
            ledger=sha(log),
            sections=sections,
            all_inputs=all_inputs,
            same_all=not changed,
            regraded=sorted(changed),
            cost=budget,
        ),
    )
    print(sha(dest), all_inputs, budget, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
