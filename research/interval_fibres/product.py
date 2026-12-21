"""Return real, inspectable pictures on the same four public notices used for Deep."""

from __future__ import annotations
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch
from research.stream_runtime import job
from research.quote_or_silence import desk
from research.follow_ink import machine
from equisymbol import read_interval as cli
from . import study as s
from .study import c


def collect(folder, model):
    # Reuse the established public-input harness, including its independent
    # source box check. Its 'reader' field points to the common optical manifest.
    report = desk.desk(folder, model)
    assert report.pop("reader") == cli.app.s.READER
    x = report["cases"]
    assert len(x) == 72
    sample = {(row["id"], row["mode"], row["question_index"]): row for row in x}
    for doc in c.read(desk.QUESTIONS):
        for i in range(len(doc["items"])):
            k = doc["id"]
            orig = sample[k, "typed", i]
            for kind in ("glyph", "native"):
                a = sample[k, kind, i]
                assert (
                    a["output_sha256"] == orig["output_sha256"]
                    and a["text"] == orig["text"]
                )
    old = c.read(desk.DESK / "results.json")
    assert (
        old["reader"] == cli.app.s.READER
        and old["examples_sha256"] == report["examples_sha256"]
    )
    assert old["exercise"] == report["exercise"]
    for key, pin in old["files"].items():
        if key.endswith(("page.png", "question.png", "page.eqg")):
            assert report["files"][key] == pin
    return report | dict(optics=cli.app.s.READER, previous=old["counts"])


def main(pin):
    cli.reader.strict.prepare()
    t = s.start("product")
    v, b = s.read("recount", pin)
    assert v["checked"]
    b.update(
        s.bind(
            s.R / "product.py",
            s.P / "read_interval.py",
            s.P / "read_quote.py",
            s.P / "quote_or_silence.py",
            "research/quote_or_silence/desk.py",
            "research/visual_evidence/grade.py",
            "research/visual_reading/reserve.py",
            desk.QUESTIONS,
            desk.DESK / "results.json",
        )
    )
    target = s.A / "examples"
    if target.exists():
        raise FileExistsError(target)
    fit = b[str(s.path("fit"))]
    with TemporaryDirectory(dir=s.W) as td, job(0.94) as owner, torch.inference_mode():
        initial = machine.sample(0)
        model = cli.load(fit, mode="conserve", device=owner.device, capture=True)
        out = Path(td) / "examples"
        report = collect(out, model)
        print("product", report["counts"], flush=True)
        torch.cuda.synchronize()
        terminal = machine.sample(0)
        gpu = owner.usage()
        c.verify(b)
        for k, digest in report["files"].items():
            f = target / k
            assert c.install(f, lambda w: w.write((out / k).read_bytes())) == digest
            f.chmod(0o644)
            f.parent.chmod(0o755)
        target.chmod(0o755)
        count = model.inventory()["total"]
    s.save(
        "product",
        t,
        b,
        law="conserve",
        fit=fit,
        parameters=count,
        gpu=gpu,
        board=[initial, terminal],
        joules=machine.consumed(initial, terminal),
        **report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
