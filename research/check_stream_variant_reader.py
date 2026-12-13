"""Original optical inputs and decoded .eqg controls for the variant reader."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from radial.stream_variant_reader import Reader, LABELS, FIT, EYE
from radial.stream_folio import png
from radial.stream_example_bank import one
from radial.stream_exchange import loads, dumps
from radial.stream_sign_readings import native
from research import fit_stream_variants as fit
from research import grade_stream_variants as grade
from research import stream_heritage as source
from research.emit_stream_inline import cpu, receipt
from research.stream_open_sign_data import read, write, sha

PUBLIC = fit.SOURCE / "reader.json"
WORDS = fit.FILES / "labels.json"


def names(bank):
    alphabet = read(source.TARGET / "alphabet.json")
    raw = json.dumps(
        [alphabet[k] for k in bank["classes"]], ensure_ascii=False, separators=(",", ":")
    ).encode()
    assert hashlib.sha256(raw).hexdigest() == LABELS
    if not WORDS.exists():
        WORDS.write_bytes(raw)
    assert sha(WORDS) == LABELS


def real_cli(joint, cell, report):
    png_bytes = png(cell.original())
    with tempfile.TemporaryDirectory(dir=fit.FILES) as td:
        td = Path(td)
        path = td / "source.png"
        path.write_bytes(png_bytes)
        times = []
        for step in ("png", "eqg"):
            start = perf_counter()
            result = subprocess.check_output(
                [
                    sys.executable,
                    "-m",
                    "radial.stream_variant_reader",
                    str(path),
                    "--out-dir",
                    str(td / step),
                ]
            )
            times.append(perf_counter() - start)
            assert (
                json.loads(result)
                == read(td / step / "reading.json")
                == json.loads(json.dumps(report, allow_nan=False))
            )
            assert one((td / step / "original.png").read_bytes()) == cell
            path = td / step / "original.eqg"
            assert one(path.read_bytes(), joint) == cell
        assert (td / "png/original.eqg").read_bytes() == path.read_bytes()
        return times


def main(pin, audit):
    assert __debug__ and not PUBLIC.exists()
    start = perf_counter()
    cg = cpu()
    assert sha(grade.RESULT) == pin and sha(fit.SOURCE / "recount.json") == audit
    result = read(grade.RESULT)
    assert sha(grade.SEAL) == result["freeze"] and sha(grade.LOG) == read(grade.SEAL)["ledger"]
    fit.restore(FIT)
    names(fit.original("test"))
    joint = native()
    t = perf_counter()
    reader = Reader.load()
    restore = perf_counter() - t
    scores = dict(np.load(grade.LOG))
    assert reader.inventory.n == 12480 and reader.inventory.count == 31038
    times = []
    mismatch = Counter()
    statuses = Counter()
    examples = {}
    drift = 0.0
    records = hashlib.sha256()
    rows = []
    path = fit.FILES / "optical-cpu.npz"
    assert not path.exists()
    with (source.TARGET / "test.bits").open("rb") as fp:
        for i, r in enumerate(source.roster("test")):
            assert fp.tell() == r["offset"]
            img = source.original(fp, r)
            t = perf_counter()
            answer = reader.predict(img)
            times.append(perf_counter() - t)
            status = answer.status
            statuses[status] += 1
            assert answer.source.original == one(img) and answer.source.original.text is None
            stream = dumps(joint.encode(answer.original))
            assert joint.read(loads(stream, joint)).cells == answer.original
            records.update(hashlib.sha256(stream).digest())
            assert answer.slot is not None
            rows.append(
                (
                    answer.slot,
                    answer.value,
                    answer.next_value,
                    answer.confidence,
                    *answer.source.probabilities,
                )
            )
            mismatch["forced"] += int(scores["slot"][i] != answer.slot)
            mismatch["retention"] += int(scores["keep"][i] != (status == "accepted"))
            drift = max(drift, abs(float(scores["p"][i]) - answer.confidence))
            examples.setdefault(status, (answer.source.original, answer.public()))
            if (i + 1) % 2000 == 0:
                print(i + 1, dict(mismatch), drift, flush=True)
        assert len(times) == 13701 and not fp.read(1)
    checks = {status: real_cli(joint, *pair) for status, pair in examples.items()}
    with path.open("xb") as out:
        np.savez(out, observed=np.array(rows))
    loaded = {
        "labels": WORDS,
        "inventory": fit.FILES / "many.eqv",
        "weights": fit.LOCAL / "all.safetensors",
        "fit": fit.FIT,
    }
    assert sha(loaded["weights"]) == EYE
    files = [
        "radial/stream_variant_reader.py",
        "radial/stream_variants.py",
        "radial/stream_example_bank.py",
        "radial/stream_open_sign.py",
        "radial/glyph_sign.py",
        "research/check_stream_variant_reader.py",
    ]
    write(
        PUBLIC,
        dict(
            result=pin,
            recount=audit,
            files={k: sha(f) for k, f in loaded.items()},
            bytes={k: f.stat().st_size for k, f in loaded.items()},
            code={k: sha(k) for k in files},
            original_orders=len(times),
            stream_sha256=records.hexdigest(),
            observations=sha(path),
            different=dict(mismatch),
            max_confidence_drift=drift,
            status=dict(statuses),
            cli_seconds_png_eqg=checks,
            load_seconds=restore,
            median_ms=float(np.median(times)) * 1000,
            p95_ms=float(np.quantile(times, 0.95)) * 1000,
            total_inference_s=sum(times),
            cpu=receipt(cg, start),
        ),
    )
    print(dict(mismatch), dict(statuses), sha(PUBLIC), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
