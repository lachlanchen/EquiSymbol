"""Consult a portable example vocabulary that may be missing the queried glyph."""

from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import torch

from .stream_absent_sign import Keep
from .stream_shelf import file_hash
from .stream_example_bank import Learner, Bank, dump_cell, manifest, ROOT, CLOSE, NBYTES


def measured(release, verification, root=ROOT):
    """Use a calibrated rejection rule only with its original reader and runtime check."""
    path = Path(root) / CLOSE.parent
    instrument = manifest(root, release)

    def load(key, digest):
        source = path / key
        if not digest or file_hash(source) != digest:
            raise ValueError("Unverified example-vocabulary record " + key)
        return json.loads(source.read_bytes())

    replay = load("absence/runtime.json", verification)
    actual = load("runtime.json", replay["earlier"])
    test = load("absence/result.json", replay["score"])
    check = load("absence/recount.json", replay["verified"])
    stored = load("absence/fit.json", test["calibration"])
    detail = replay["details"]["main"]
    samples = test["main"]["methods"]["keep"]
    measured = detail["metrics"]
    correct = measured.get("correct", 0)
    incorrect = measured.get("false", 0)
    fraction = correct / max(1, detail["timing"]["n"] - measured.get("preserved", 0))
    if not (
        test["qualified"]["relative"]
        and instrument["choice"] == test["choice"] == stored["choice"]
        and actual["score"] == test["previous"]
        and actual["release"] == release
        and test["bindings"]["radial/stream_absent_sign.py"]
        == file_hash(Path(root) / "radial/stream_absent_sign.py")
        and check["result"] == replay["score"]
        and stored["offset"] == test["offset"]
        and stored["cutoffs"] == test["cutoffs"]
        and detail["timing"]["n"] == samples["present"] + samples["absent"]
        and correct >= samples["present"] * 0.40
        and incorrect <= samples["absent"] * 0.05
        and fraction >= 0.90
    ):
        raise ValueError("Unqualified missing-sign reader")
    return Keep(stored["offset"], stored["cutoffs"]["keep"])


def cli():
    from .stream_sign_readings import native

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True)
    parser.add_argument("--verification", required=True)
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--query", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    p = parser.parse_args()
    if max(p.query.stat().st_size, p.bank.stat().st_size) > NBYTES:
        parser.error("Use a smaller query image or vocabulary")
    torch.set_num_threads(1)
    rule = measured(p.release, p.verification)
    reader = Learner.load(p.release)
    joint = native()
    bank = Bank.deserialize(joint, p.bank.read_bytes())
    result, detail = rule.apply(reader, bank, p.query.read_bytes(), joint=joint)
    p.out.mkdir(parents=True, exist_ok=False)
    report = dict(
        **result.report(),
        law=asdict(detail) if detail else None,
        rule=asdict(rule),
        verification=p.verification,
        release=p.release,
        bank=file_hash(p.bank),
        original=dump_cell(p.out, "source", result.observation.original, joint),
        output=dump_cell(p.out, "answer", result.reply, joint),
    )
    (p.out / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    cli()
