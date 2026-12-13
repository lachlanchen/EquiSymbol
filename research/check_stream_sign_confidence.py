"""Read the decision from the CPU measurements and reproduce all primary counts."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from radial.glyph_sign import PRINT
from radial.stream_sign_confidence import Calibrated, measurements
from radial.stream_sign_readings import native
from radial.stream_example_bank import one
from radial.stream_folio import png
from radial.stream_variant_reader import LABELS
from research import grade_stream_sign_confidence as grade
from research import check_stream_variant_reader as cli
from research import stream_heritage as images
from research.emit_stream_inline import cpu, receipt
from research.stream_open_sign_data import read, sha, write

REPORT = grade.fit.ROOT / "replay.json"


def check_cli(joint, pin, answer):
    with tempfile.TemporaryDirectory(dir=grade.fit.base.FILES) as work:
        d = Path(work)
        path = d / "in.png"
        cell = answer.original.cells[0]
        path.write_bytes(png(cell.original()))
        times = []
        for name in ["png", "eqg"]:
            out = d / name
            t = perf_counter()
            raw = subprocess.check_output(
                [
                    sys.executable,
                    "-m",
                    "radial.stream_sign_confidence",
                    str(path),
                    "--calibration",
                    pin,
                    "--out-dir",
                    str(out),
                ]
            )
            times.append(perf_counter() - t)
            assert (
                json.loads(raw) == read(out / "reading.json") == json.loads(json.dumps(answer.public()))
            )
            assert one((out / "original.png").read_bytes()) == cell
            path = out / "original.eqg"
            assert one(path.read_bytes(), joint) == cell
        return times


def main(pin, sources):
    start = perf_counter()
    cg = cpu()
    assert __debug__ and not REPORT.exists() and sha(grade.RESULT) == pin and sha(cli.PUBLIC) == sources
    reference = read(grade.RESULT)
    fixed = grade.raw(reference["seal"])
    trained = read(grade.SEAL)["fit"]
    model = Calibrated.load(trained)
    path = grade.fit.base.FILES / "optical-cpu.npz"
    assert sha(path) == read(cli.PUBLIC)["observations"] and sha(cli.WORDS) == LABELS
    values = np.load(path)["observed"]
    slots = values[:, 0].astype(np.int64)
    prob = values[:, 4:]
    count = model.counts[slots]
    max_kind = prob.argmax(1)
    good = (max_kind < PRINT) & (values[:, 1] > values[:, 2])
    x = measurements(*values[:, 1:4].T, prob, count)
    estimate, score, keep = model.policy.apply(x, good)
    changed = int(np.sum(keep != fixed["full"]))
    assert np.array_equal(slots, fixed["slot"])
    # Reconstruct the risk from the sealed optical observations without
    # either the reader's feature maker or its probability calculator.
    camera = np.load(grade.fit.base.LOCAL / "all-test.npz")["kind"].astype(float)
    cam = np.exp(camera - camera.max(1)[:, None])
    stages = cam[:, :PRINT] / cam.sum(1)[:, None]
    p = fixed["p"]
    logits = np.log(p.clip(1e-30)) - np.log((1 - p).clip(1e-30))
    packed = np.load(grade.fit.old.LOG)
    history = stages.sum(1)
    support = np.diff(np.load(grade.fit.base.prior.emit.BASE)["offsets"])[slots]
    assert np.array_equal(count, support)
    u = np.log(1.0 + support)
    proposed = np.column_stack(
        (
            np.ones(len(slots)),
            packed["best"],
            packed["best"] - packed["second"],
            logits.clip(-18, 18),
            history,
            u,
            stages,
            u[:, None] * stages,
        )
    )
    weights = np.array(model.policy.coefficient)
    a, b = np.exp(proposed @ weights).T
    independent = (a - model.policy.penalty * b) / (1 + a + b)
    valid = (camera.argmax(1) < PRINT) & (packed["best"] > packed["second"])
    assert np.array_equal(valid & (independent >= model.policy.cutoff), fixed["full"])
    residual = float(max(abs(independent - fixed["full_utility"])))
    assert residual < 1e-6
    old = images.TARGET / "selective" / "outputs.npz"
    assert sha(old) == read(images.PUBLIC / "selective/freeze.json")["ledger"]
    strict = np.load(old)["direct"].astype(bool)
    earlier = np.load(grade.fit.base.LOCAL / "test-observations.npz")["predecessor"]
    targets = [r["c"] for r in images.roster("test")]
    seq = {}
    ids = np.array([seq.setdefault(c, len(seq)) for c in targets])
    names = {v: i for i, v in enumerate(read(cli.WORDS))}
    actual = np.array([names.get(t, -1) for t in targets])
    success = actual == fixed["slot"]
    comparisons = dict(
        small=fixed["small"],
        scalar=fixed["scalar"],
        full=fixed["full"],
        variant=packed["keep"],
        earlier=strict,
    )
    won = {}
    for k, admit in comparisons.items():
        won[k] = admit & (earlier if k == "earlier" else success)
        saved = reference["all"][k]
        assert saved["correct"] == won[k].sum() and saved["wrong"] == admit.sum() - won[k].sum()
        assert saved["false_unseen"] == (admit & (actual < 0)).sum()
    names = [k for k in comparisons if k != "full"]
    table = np.zeros((len(seq), len(names) + 1), np.int64)
    np.add.at(
        table,
        ids,
        np.column_stack([np.ones(len(ids), int)] + [won["full"].astype(int) - won[k] for k in names]),
    )
    rng = np.random.Generator(np.random.PCG64(849711))
    draws = []
    for _ in range(200):
        pick = table[rng.integers(len(table), size=(50, len(table)))].sum(1)
        draws.extend(pick[:, 1:] / pick[:, :1])
    for k, ci in zip(names, np.percentile(draws, [2.5, 97.5], axis=0).T, strict=True):
        row = reference["paired"][k]
        assert np.array_equal(ci, row["interval"])
        assert (
            row["gained"] == (won["full"] & ~won[k]).sum()
            and row["lost"] == ((~won["full"]) & won[k]).sum()
        )
    joint = native()
    fixtures = {}
    # The first occurrence of each accept/reject transition against the base.
    with (images.TARGET / "test.bits").open("rb") as fp:
        for i, r in enumerate(images.roster("test")):
            tag = f'{int(packed["keep"][i])}-{int(keep[i])}'
            if tag in fixtures:
                continue
            d = model.predict(images.original(fp, r))
            assert d.record.slot == int(slots[i]) and (d.reading is not None) == keep[i]
            fixtures[tag] = check_cli(joint, trained, d)
    write(
        REPORT,
        dict(
            result=pin,
            source=sources,
            implementation=sha(__file__),
            input_rows=len(keep),
            accepted_changed=changed,
            maximum_probability_difference=float(np.max(abs(fixed["full_probs"] - estimate))),
            maximum_utility_drift=float(np.max(abs(fixed["full_utility"] - score))),
            independent_utility_drift=residual,
            intervals=len(names),
            decisions=len(won) * len(keep),
            recommend=not changed and all(reference["checks"].values()),
            times_png_then_eqg=fixtures,
            cpu=receipt(cg, start),
        ),
    )
    print(changed, sha(REPORT))


if __name__ == "__main__":
    main(*sys.argv[1:])
