"""Open only the common fitted weights. Try actual pictures and the local interface."""

from collections import Counter
from pathlib import Path
import os
import sys
from time import perf_counter

from .observe import restore_opens

PLAN = "286f5ea431247e7de013f652069b8a62fb2f863625540cc90eaf149f35a0fb6d"
TITLE = "single-writer"
P = Path("research/single_writer")


class State:
    def __init__(self, app, expected, signature):
        self.app = app
        self.calls = Counter()
        self.expected = expected
        self.signature = signature
        self.verify()

    def verify(self):
        assert self.expected == self.signature(self.app.net)
        assert all(t.enabled for t in self.app.net.deltas())

    def submit(self, page, operation, question=None, **kw):
        try:
            out = self.app.submit(page, operation, question, **kw)
        finally:
            self.verify()
        self.calls[operation] += 1
        return out


def check_inputs(c, root, parent, receipt):
    from research.shared_courses import study as s
    from equisymbol.single_writer import release

    assert receipt == release.CHECK
    summary = s.read("check", receipt)
    verdict = s.read("score", summary["score"])
    check = s.read("verify", verdict["check"])
    assert check["outputs"] == verdict["outputs"]
    doc = s.read("outputs", check["outputs"])
    assert doc["fit"] == verdict["fit"]
    trained = s.read("fit", doc["fit"])
    signed, terminal, kept = release.model()
    assert (
        trained["terminal"] == terminal == doc["terminal"]
        and trained["files"]["common.safetensors"] == signed
    )
    paths = [
        c.check(parent / "protocol.md", PLAN),
        s.path("check"),
        s.path("score"),
        s.path("verify"),
        s.path("outputs"),
        s.path("fit"),
        *sorted(P.glob("*.py")),
        *sorted(Path("equisymbol/single_writer").glob("*.py")),
        *sorted(Path("equisymbol/studio_ink").glob("*.py")),
        *sorted(Path("equisymbol/studio_ink/ui").glob("*")),
        "research/glyph_studio/examples.py",
        "research/glyph_studio/individual.py",
        "equisymbol/glyph_studio/numerals.py",
        "equisymbol/letter_parts/marks.py",
        c.check(
            "evidence/stream-v1/glyph-studio/keyboard.json",
            "7849eafbb204e27dc5541562182e0641bb53d0dbac2ce42473e9541d27c743f7",
        ),
        "research/studio_ink/browser.py",
        "research/studio_ink/cases.py",
        "research/answer_runs/browser.py",
        "research/written_numbers/check.py",
        "research/shared_courses/emit.py",
        "equisymbol/phrase_ink/runtime.py",
        "equisymbol/letter_parts/desk.py",
        "equisymbol/answer_runs/desk.py",
        "equisymbol/paired_stream.py",
        "equisymbol/answer_runs/decoder.py",
        "tests/test_single_writer.py",
        "tests/test_single_replay.py",
        "tools/ilm-single-writer",
    ]
    return doc, signed, terminal, kept, c.pins(paths)


def main(pin):
    from research.visual_dialogue import common as c
    from equisymbol.single_writer.desk import ADAPTER, configure, assemble

    os.umask(0o077)
    clock = c.start()
    assert (
        len(os.sched_getaffinity(0)) == 1 and os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    )
    assert int(c.cost(clock)["memory.max"]) <= 14 << 30
    parent = c.BASE / TITLE
    root = c.HOME / TITLE
    root.mkdir(exist_ok=True, mode=0o700)
    assert (
        not root.is_symlink()
        and root.stat().st_uid == os.getuid()
        and not (root.stat().st_mode & 0o077)
    )
    dest = parent / "verify.json"
    assert not dest.exists()
    import torch
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(0)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(
        min(0.9, (16 << 30) / torch.cuda.get_device_properties(0).total_memory)
    )
    from research.phrase_ink.learn import signature
    from research.answer_runs.study import earlier
    from equisymbol.coherent_reading.reader import Reader

    with restore_opens(c.HOME, ADAPTER) as opened:
        doc, digest, terminal, kept, bind = check_inputs(c, root, parent, pin)
        configure(digest)
        from . import originals, examples, browser

        board = earlier.energy.energy()
        started = perf_counter()
        assets = {}
        with Reader() as reader:
            unit = State(assemble(reader, digest), terminal, signature)
            torch.cuda.synchronize()
            loaded = perf_counter() - started
            print("One update restored", digest, round(loaded, 2), flush=True)
            ledger, repeated = originals.exercise(unit, doc)
            print("Original calls", repeated["all"], flush=True)
            samples = examples.run(unit, assets)
            print("Stream edits", samples["edit"]["follows"], flush=True)
            web = browser.exercise(unit, assets, samples, kept)
            unit.verify()
            calls = unit.calls
            print("Verified states", calls, flush=True)
        measured = earlier.energy.measure(board)
        assert measured["allocated"] < 18 << 30
        c.verify(bind)
    assert len(ledger) == 32 and sum(map(len, assets.values())) < (500 << 20)
    record = root / "ledger.gz"
    files = {record.name: c.rows(record, ledger)}
    assert sum(map(len, assets.values())) + record.stat().st_size <= 512 << 20
    images = {}
    for k, value in assets.items():
        assert Path(k).name == k and k.endswith((".png", ".eqr"))
        images[k] = c.install(parent / "examples" / k, lambda f: f.write(value))
        assert images[k] == c.digest(value)
    cost = c.cost(clock)
    assert cost["memory.swap.peak"] == "0" and cost["wall_s"] <= 5400
    evidence = dict(
        stage="verify",
        verified=True,
        bindings=bind,
        files=files,
        assets=images,
        cost=cost,
        check=pin,
        sha=digest,
        terminal=terminal,
        recommend=kept,
        load_s=loaded,
        calls=calls,
        open_events=opened,
        board=measured,
        replay=repeated,
        samples=samples,
        web=web,
    )
    checksum = c.save(dest, evidence)
    assert c.read(dest, checksum)["verified"]
    print(dest, checksum, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
