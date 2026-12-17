"""Verify numerical and physical agreement without joining any answer keys."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import sys
from time import perf_counter
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows
from research.visual_phrases import focused_replay as checks
from research.visual_reading import replay
from research.question_change import paths as d
from . import emit, release, program, selection, reserve as r

OUT = r.PUBLIC / "execution.json"
FOLDER = r.PRIVATE / "execution"


def deploy(reader, option):
    out = program.build(reader, option)
    if out is not reader:
        out.aux_bytes = reader.aux_bytes + out.host_bytes
    return out


def binding(decision, bound_trial, short_trial, version=""):
    if not __debug__:
        raise ValueError("Require execution verification")
    selected = selection.verify(decision)
    which = selected["short"]
    trial = {
        "bound": program.verify("bound", bound_trial, version),
        which: program.verify(which, short_trial, version),
    }
    assert trial[which]["bindings"]["source"] == decision
    old = emit.history()["inputs"][0]
    new = read(selection.DEV)["native"]
    earlier = d.read(emit.previous.OUT, old)
    assert earlier["files"] == {f: sha(emit.previous.FOLDER / f) for f in emit.previous.FILES}
    short = emit.closed("development", new)
    assert earlier["bindings"]["plan"] == short["bindings"]["plan"] == emit.STUDY
    assert earlier["bindings"]["models"] == release.REFERENCE
    assert short["bindings"]["models"] == selected["release"]
    assert earlier["bindings"]["manifests"]["bound"] == trial["bound"]["bindings"]["manifest"]
    assert short["bindings"]["methods"][which]["manifest"] == trial[which]["bindings"]["manifest"]
    return dict(
        inputs=[decision, bound_trial, short_trial, version],
        references={"bound": old, which: new},
        execution={k: x["comparison"]["selected"] for k, x in trial.items()},
        code={
            str(Path(p).resolve().relative_to(Path.cwd())): sha(p)
            for p in (__file__, checks.__file__, emit.__file__, replay.__file__)
        },
        model=selected["release"],
    )


def eligibility(rows):
    summary = checks.summarize(rows)
    return summary["complete"]


def verify(pin, decision):
    x = d.read(OUT, pin)
    b = x["bindings"]
    assert b["inputs"][0] == decision and b == binding(*b["inputs"])
    assert x["files"] == {f: sha(FOLDER / f) for f in (*emit.previous.FILES, "agreement.gz")}
    outcomes = list(load_rows(FOLDER / "agreement.gz", x["files"]["agreement.gz"]))
    chosen = {}
    for arm, option in b["execution"].items():
        rows = [z for z in outcomes if z["camera"] == arm]
        if option == "ordinary":
            assert not rows and x["agreement"][arm] is None
            chosen[arm] = option
        else:
            assert len(rows) == 3080
            assert checks.summarize(rows) == x["agreement"][arm]
            chosen[arm] = option if eligibility(rows) else "ordinary"
    assert chosen == x["admitted"]
    return chosen


def verify_arm(arm, pin, docs, photos, fresh, repeated, folder):
    original = emit.previous.FOLDER if arm == "bound" else emit.paths("development")[1]
    saved = d.read(emit.previous.OUT if arm == "bound" else emit.paths("development")[0], pin)
    old = list(
        x for x in load_rows(original / "calls.gz", saved["files"]["calls.gz"]) if x["camera"] == arm
    )
    assert len(old) == len(fresh) == 3080 and len(repeated) == 768
    records = []
    with ExitStack() as stack:
        files = {
            (i, name): stack.enter_context(ZipFile(root / (name + ".zip")))
            for i, root in enumerate((original, folder))
            for name in ("answers", "crops")
        }

        def lookup(i, name, digest):
            return None if digest is None else replay.verify.verified_bytes(files[i, name], digest)

        for i, (meta, src, dst) in enumerate(zip(emit.work(docs, photos, arm), old, fresh, strict=True)):
            for x in src, dst:
                assert x == meta | replay.price(x) | dict(reply=x["reply"])
            v = checks.equivalent(src["reply"], dst["reply"], lookup)
            records.append(
                dict(
                    camera=arm,
                    index=i,
                    format=meta["format"],
                    condition=meta["condition"],
                    repeats=0,
                    stable=0,
                    **v,
                )
            )
        for (sweep, i), t in zip(emit.q.sweeps(fresh), repeated, strict=True):
            assert (t["camera"], t["sweep"], t["index"]) == (arm, sweep, i)
            assert t["verified"] == (t["difference"] is None)
            records[i]["repeats"] += 1
            records[i]["stable"] += int(t["verified"])
        assert all(x["repeats"] == (3 if y["clock"] else 0) for x, y in zip(records, fresh, strict=True))
    return records


@torch.inference_mode()
def main(*args):
    t = perf_counter()
    emit.base.train.bounds(20, True)
    emit.base.numerical()
    if OUT.exists() or FOLDER.exists():
        raise FileExistsError("Preserve execution selection")
    b = binding(*args)
    book = d.read(release.OUT, b["model"])
    _, docs = emit.dev.inputs(emit.STUDY)
    photos = read(emit.dev.LEDGER)
    assert len(docs) == len(photos) == 385
    controls = d.read(release.prior.OUT, release.REFERENCE)
    with TemporaryDirectory(dir=r.PRIVATE) as tmp, emit.base.train.job(0.78) as owner:
        assert owner.world == 1
        root = Path(tmp) / "verification"
        root.mkdir()
        start = emit.base.train.energy(owner.gpus)
        calls, clock, models = {}, {}, {}
        with ExitStack() as stack:

            def archive(name):
                return stack.enter_context(
                    ZipFile(root / (name + ".zip"), "x", compression=ZIP_DEFLATED)
                )

            files = (
                stack.enter_context(ZipFile(emit.previous.PAGES)),
                archive("crops"),
                archive("answers"),
                set(),
                set(),
            )
            for arm, option in b["execution"].items():
                if option == "ordinary":
                    continue
                config = (controls if arm == "bound" else book)["models"][arm]
                calls[arm], clock[arm], models[arm] = emit.answers(
                    arm, book, docs, photos, files, owner, t, dict(config, execution=option)
                )
        verdicts = {}
        allowed = {}
        report = []
        for arm, option in b["execution"].items():
            if option == "ordinary":
                verdicts[arm] = None
                allowed[arm] = "ordinary"
                continue
            panel = verify_arm(arm, b["references"][arm], docs, photos, calls[arm], clock[arm], root)
            verdicts[arm] = checks.summarize(panel)
            allowed[arm] = option if eligibility(panel) else "ordinary"
            report.extend(panel)
            print(arm, verdicts[arm]["total"], flush=True)
        for name, data in (
            ("calls.gz", sum(calls.values(), [])),
            ("clock.gz", sum(clock.values(), [])),
            ("agreement.gz", report),
        ):
            h = save_rows(root / name, data)
            assert list(load_rows(root / name, h)) == data
        assert binding(*args) == b
        files = {f: sha(root / f) for f in (*emit.previous.FILES, "agreement.gz")}
        cost = emit.base.train.guard(t)
        assert cost["wall_seconds"] < 5400 and cost["swap"] == 0
        root.rename(FOLDER)
        write(
            OUT,
            dict(
                bindings=b,
                before=start,
                models=models,
                agreement=verdicts,
                admitted=allowed,
                files=files,
                cost=cost,
            ),
        )
        assert verify(sha(OUT), args[0]) == allowed
        print("execution", allowed, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
