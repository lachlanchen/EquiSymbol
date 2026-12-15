"""Check the three models actually shipped to the browser on the frozen visual panels."""

from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack
from pathlib import Path
from time import perf_counter
import struct
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
from radial import build_bilingual as build, stream_glance_cpu as native
from research import grade_stream_parallel as grade, verify_stream_glance as old
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write

run = grade.run
BROWSER = build.FOLDER / "reader"
DRIVER = Path("research/bilingual_offline.mjs")
SOURCE = run.DEST.parent / "reader"
ROWS = SOURCE / "rows.jsonl.gz"
SITE = SOURCE / "bilingual.html"
REPLAY = BROWSER / "numerical.json"
PRODUCER = "f1f4381e48105d412c245148f3f753ad706c811a417b47e003671ea79469678c"
RESULT = "5ffa6541bc8c08e08393e7d6b8cb01a3d75e830cc8f667c5f7f03b9bc5a536d8"
ORDER = {"original": "shift", "more": "more", "together": "together"}


@contextmanager
def offline(edition, html):
    programs = [(build.HOME / f).read_bytes() for f in ("core.js", "bilingual.js")]
    assert all(html.count(s) == 1 for s in programs)
    with tempfile.TemporaryDirectory() as work:
        src = Path(work) / "reader.mjs"
        src.write_bytes(b"\n".join([*programs, DRIVER.read_bytes()]))
        with subprocess.Popen(
            ["node", "--max-old-space-size=512", str(src), str(SITE)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as proc:
            try:
                for key in ORDER:
                    assert proc.stdout.read(32).hex() == edition["arms"][key]["data_sha256"]
                yield proc
                proc.stdin.close()
                assert proc.stdout.read(1) == b"" and proc.wait(timeout=20) == 0
            finally:
                if proc.poll() is None:
                    proc.terminate()


def transfer(proc, obs, hide):
    n, q, k = len(obs.index), obs.query, len(obs.pictures)
    src = np.rint(255 * obs.pictures).astype("u1")
    assert np.array_equal(native.LEVELS[src], obs.pictures)
    proc.stdin.write(struct.pack("<IIII", q, n, k, int(hide)))
    proc.stdin.write(obs.index.astype("<i4", copy=False).tobytes())
    proc.stdin.write(src.tobytes())
    proc.stdin.flush()
    side = obs.margins
    duration = 0.0
    if hide:
        (duration,) = struct.unpack("<d", proc.stdout.read(8))
        ids = np.frombuffer(proc.stdout.read(n * 4), dtype="<i4")
        assert np.all(ids[:q] == 0) and ids[q:].min() == 1
        used = np.unique(obs.index[q:])
        assert len(used) == int(ids.max()) and len(used) == len(set(ids[q:]))
        ink = np.frombuffer(proc.stdout.read(256 * (len(used) + 1)), dtype="u1").reshape(-1, 256)
        assert np.all(ink[0] == 0) and np.array_equal(ink[ids[q:]], src[obs.index[q:]])
        side = side.copy()
        side[:, 8:] = 0
        assert np.array_equal(native.layout(ids, q), side)
    return side.tobytes(), duration


def response(proc, n, layout, ref, old_row, p, raw):
    prob, second, ms = struct.unpack("<3d", proc.stdout.read(24))
    address = proc.stdout.read(288)
    assert proc.stdout.read(len(layout)) == layout
    scores = np.frombuffer(proc.stdout.read(n * 96 * 4), dtype="<f4").reshape(n, 96)
    error = old.difference(scores, ref)
    choice = native.decode(scores, p)
    assert ms >= 0 and choice.coordinate == address and 0 <= second <= prob <= 1
    assert abs(choice.probability - prob) < 2e-6 and abs((choice.alternative or 0) - second) < 2e-6
    other, same = old.transform(choice, old_row, p, raw)
    assert same or not error["certified"]
    return dict(
        **error,
        address=same,
        ink=(choice.pictures == raw),
        left=other["left"],
        right=other["right"],
        ms=ms,
        score_sha256=build.digest(scores.tobytes()),
        answer=other["sha256"],
        wires=build.digest(address),
        mass_difference=abs(float(old_row["probability"]) - prob),
    )


def collect(proc, rows):
    with ExitStack() as stack:
        matrices = {
            k: stack.enter_context((run.DEST / (k + ".logits")).open("rb")) for k in ORDER.values()
        }
        z = stack.enter_context(ZipFile(run.DEST / "answers.zip"))
        original = native.Reader(build.stored("original"))
        for i, (r, (meta, q, p)) in enumerate(zip(rows, run.requests(), strict=True)):
            assert all(r[k] == v for k, v in meta.items())
            t = perf_counter()
            obs = original.observe(q, p)
            observation_seconds = perf_counter() - t
            hide = r["view"] == "erased"
            layout, cost = transfer(proc, obs, hide)
            arms = {}
            for name, k in ORDER.items():
                reply = r["arms"][k]
                ref = old.reference(matrices[k], len(p), r["scores"][k])
                raw = old.grade.picture(z.read(reply["rgba"]))
                arms[name] = response(proc, len(p), layout, ref, reply, p, raw)
            yield dict(
                ordinal=i,
                section=r["section"],
                view=r["view"],
                source=r["p_pixels"],
                question=r["q_pixels"],
                redact_ms=cost,
                prepare_seconds=observation_seconds,
                arms=arms,
            )
            if (i + 1) % 256 == 0:
                print("Read", i + 1, flush=True)
        assert all(not f.read(1) for f in matrices.values())


def summary(outcomes):
    by = {}
    for name in ORDER:
        arm = [v["arms"][name] for v in outcomes]
        by[name] = dict(
            n=len(arm),
            matches=sum(r["address"] for r in arm),
            ink=sum(r["ink"] for r in arm),
            certified=sum(r["certified"] for r in arm),
            candidates=sum(r["candidates"] for r in arm),
            maximum_score_error=max(r["score_error"] for r in arm),
            maximum_probability_error=max(r["mass_difference"] for r in arm),
            p50_ms=float(np.median([r["ms"] for r in arm])),
            p95_ms=float(np.percentile([r["ms"] for r in arm], 95)),
        )
    return by


def main(pin):
    started = perf_counter()
    cg = cpu()
    assert __debug__ and not REPLAY.exists() and not ROWS.exists()
    assert sha(BROWSER / "build.json") == pin and sha(grade.RESULT) == RESULT
    html, edition = build.build()
    assert edition == read(BROWSER / "build.json") and html == SITE.read_bytes()
    assert all(sha(Path(k)) == v for k, v in edition["bindings"].items())
    baseline, rows = run.recorded(PRODUCER)
    assert len(rows) == 6752
    with offline(edition, html) as proc:
        save_rows(ROWS, collect(proc, rows))
    key = sha(ROWS)
    result = list(load_rows(ROWS, key))
    assert len(result) == len(rows) and all(v["ordinal"] == i for i, v in enumerate(result))
    checks = summary(result)
    by = defaultdict(list)
    for row in result:
        by[row["section"] + "/" + row["view"]].append(row)
    changed = Counter()
    erased = [r["redact_ms"] for r in result if r["view"] == "erased"]
    # Only a real movement triggers a new check of the accepted address sets.
    if any(v["matches"] < len(rows) for v in checks.values()):
        labels = grade.labels(baseline)
        previous = load_rows(grade.GRADES, read(grade.RESULT)["ledger"])
        for r, v, original, (_, _, p) in zip(rows, result, previous, run.requests(), strict=True):
            if all(a["address"] for a in v["arms"].values()):
                continue
            _, spans = grade.entry(r, p, labels)
            for k, arm in v["arms"].items():
                ok = (arm["left"], arm["right"]) in spans
                prev = original["arms"][ORDER[k]]["exact"]
                if ok != prev:
                    tag = "/".join([r["section"], r["view"], original["language"], k])
                    changed[tag + ("/gain" if ok else "/loss")] += 1
    write(
        REPLAY,
        dict(
            producer=PRODUCER,
            grades=RESULT,
            build=pin,
            rows=key,
            program=sha(Path(__file__)),
            driver=sha(DRIVER),
            node=subprocess.check_output(["node", "--version"], text=True).strip(),
            page=edition["page_sha256"],
            answers=len(rows) * len(ORDER),
            arms=checks,
            median_thumbnail_seconds=float(np.median([v["prepare_seconds"] for v in result])),
            erase_count=len(erased),
            median_erase_ms=float(np.median(erased)),
            views={k: summary(v) for k, v in by.items()},
            changes=dict(changed),
            cost=receipt(cg, started),
        ),
    )
    print(checks, changed)


if __name__ == "__main__":
    main(*sys.argv[1:])
