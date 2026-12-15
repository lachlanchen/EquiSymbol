"""Revisit two archived anonymous score bands, without invoking either network."""

from __future__ import annotations
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np

from radial.stream_edges import Edges
from radial.stream_contrast import compare
from research import grade_stream_glance as prior
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, write, sha

run = prior.run
HOME = run.extra.PUBLIC / "contrast"
STORE = run.extra.PRIVATE / "contrast"
LEDGER = STORE / "responses.jsonl.gz"
IMAGES = STORE / "deliveries.zip"
BIND = HOME / "freeze.json"
PLAN = "a16679d8ff1aeaea30b5d1723229387e87755642221fd8100ad7b0540371a2a4"
HISTORICAL = "dcbea60ba51b12860a1b518ba54a50c8f1ddddfb4dbb6256c9de82a0f1319cac"
ORIGINAL = "9b123c11baa735b55756a8c46f1d948641dbd82db03c225f927ebcb5f874760c"
SOURCES = (
    "research/contrast_glance.py",
    "radial/stream_contrast.py",
    "radial/stream_edges.py",
    "research/emit_stream_glance.py",
    "research/grade_stream_glance.py",
)
N = 2459


def sources():
    if not __debug__ or sha(HOME / "design.md") != PLAN or sha(run.FREEZE) != HISTORICAL:
        raise ValueError("Wrong design or source")
    info = read(run.FREEZE)
    for p, h in info["bindings"]["files"].items():
        if sha(Path(p)) != h:
            raise ValueError(f"Changed dependency {p}")
    table = list(load_rows(run.NEW / "answers.jsonl.gz", info["files"]["answers.jsonl.gz"]))
    assert info["replies"] == len(table)
    return table


def mixed(data):
    for row in data:
        if row["view"] == "mixed":
            assert row["section"] in run.SECTIONS[:3]
            yield row


def bands(rows):
    # Only the selected bytes are used. Each block is already addressed in
    # the original output ledger. Read intact and control from the same row.
    with ExitStack() as ctx:
        files = {k: ctx.enter_context((run.NEW / (k + ".logits")).open("rb")) for k in run.NAMES}
        for row in rows:
            n = row["sizes"][1]
            models = run.ACTIONS if row["section"] == "new" else run.ARMS
            assert set(row["scores"]) == set(run.scheduled(row))
            available = {}
            for key in row["scores"]:
                f = files[key]
                size = 4 * n * prior.primary.W
                if row["view"] != "mixed":
                    f.seek(size, 1)
                    continue
                raw = f.read(size)
                assert len(raw) == size and sha256(raw).hexdigest() == row["scores"][key]
                available[key] = np.frombuffer(raw, "<f4").reshape(n, prior.primary.W)
            if row["view"] == "mixed":
                assert len(available) == 2 * len(models)
                yield row, models, available
        assert all(f.tell() == (run.NEW / (k + ".logits")).stat().st_size for k, f in files.items())


def pages(joint):
    for section in run.SECTIONS[:3]:
        for source, _, page in run.roster(section, joint):
            if source["view"] == "mixed":
                yield source, page


def emit(data, joint, z):
    stats = Counter()
    saved = set()
    log = []
    for (row, keys, x), (source, p) in zip(bands(data), pages(joint), strict=True):
        assert source == {k: row[k] for k in source} and p.fingerprint == row["p_pixels"]
        answers = {}
        measures = {}
        for k in keys:
            a, b = x[k], x[k + "-erased"]
            for name, m in ((k, a), (k + "-erased", b)):
                prior.primary.verify_score(m.tobytes(), len(p), row["arms"][name])
            change = compare(a, b)
            measures[k] = dict(
                certified=change.certified,
                normalizer=change.normalizer,
                triangular=change.triangular,
                tv=change.tv,
            )
            for kind, r in [("bounded", change.bounded), ("ratio", change.ratio)]:
                factor = Edges(r.left, r.right - r.left)
                out = SimpleNamespace(
                    visual=factor.subset(p).strip_labels(),
                    edges=factor.pack(),
                    left=r.left,
                    probability=r.probability,
                    runner_up=r.runner_up,
                )
                arm = k + "-" + kind
                answers[arm] = run.emit_row(out, arm, p, z, saved)
                stats["cells"] += len(out.visual)
            stats["charts"] += 1
            stats["matrix_cells"] += a.size * 2
        log.append(dict(**source, arms=answers, diagnostics=measures))
        stats["questions"] += 1
        if len(log) % 512 == 0:
            print("reconstructed", len(log))
    assert stats["charts"] == N * 4 + 903 and stats["questions"] == N
    stats["unique"] = len(saved)
    return log, stats


def main(pin):
    t = perf_counter()
    cg = cpu()
    if pin != PLAN or BIND.exists() or STORE.exists():
        raise ValueError("Wrong registration or locked archive")
    data = sources()
    _, joint = run.lexicon()
    STORE.mkdir(parents=True, mode=0o700)
    with ZipFile(IMAGES, "x", compression=ZIP_DEFLATED, compresslevel=2) as z:
        rows, stats = emit(data, joint, z)
    digest = save_rows(LEDGER, rows)
    cost = receipt(cg, t)
    assert cost["seconds"] < 1800 and cost["swap_bytes"] == 0
    out = dict(
        design=PLAN,
        original=HISTORICAL,
        bindings={s: sha(Path(s)) for s in SOURCES},
        cost=cost,
        ledger=digest,
        pictures=sha(IMAGES),
        counts=stats,
    )
    write(BIND, out)
    print(sha(BIND), stats, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
