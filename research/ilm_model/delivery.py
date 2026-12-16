"""Verify small and full visual writers without the training tree.

Arguments in order are external digests of the two v0.8 install reports
(base, future), the student additional freeze, the future translation
freeze and the original correction replay. Keep all private images local.
"""

from __future__ import annotations

from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from equisymbol.draft import Draft
from radial import stream_written_page as native
from radial.stream_folio import Folio, Glyph
from radial.stream_ink_sheet import sheet
from research import check_ink_wheel as old
from research.emit_stream_inline import receipt
from research.glyph_law.student import emit as compact
from research.glyph_law.lessons import replay
from research.glyph_law.future import emit as future
from research.ilm_model.probe import sign
from research.stream_legend import read, write, sha

PUBLIC = Path("evidence/stream-v1/ilm/model")
RULE = "5c9091d1ad576cdab022592613bd9bb737579c9cc70f4aa7df806f15f01db4a6"
LOCAL = Path(".local/stream-v1/ilm/model")
PROBE = Path("research/ilm_model/probe.py")
OLD = {"base": old.PUBLIC / "base.json", "future": old.PUBLIC / "future.json"}
TRIALS = ("shared", "solo", "guided", "detached", "displaced", "ahead")


def authenticated(file, pin):
    if len(pin) != 64 or sha(file) != pin:
        raise ValueError("Evidence digest mismatch", file)
    return read(file)


def classes(old1, old2, extra, translation, course):
    first = authenticated(OLD["base"], old1)
    later = authenticated(OLD["future"], old2)
    assert first["mode"] == "base" and later["mode"] == "future"
    assert first["inventory"]["digest"] == later["inventory"]["digest"]
    assert later["seal"] == translation
    small, s = compact.check(compact.EXTRA, extra)
    original, f = future.check("translations", translation)
    assert read(future.sealed("translations"))["prior"] == first["seal"]
    assert len(small[compact.EXTRA]) == 448 and len(original["translations"]) == 2048
    previous = authenticated(replay.PUBLIC / "result.json", course)
    assert previous["translations"] == first["seal"]
    assert s["shared"]["release"] == f["shared"]["release"] == previous["fit"]
    return original["translations"], small[compact.EXTRA], f, s, previous["before"]


def lesson_images(root, original):
    rows = replay.selected()
    assert len(rows) == len(original) == 10
    cases = []
    for k, ((task, locale, source, lesson), verified) in enumerate(zip(rows, original, strict=True)):
        assert lesson is not None and verified["covered"]
        assert (task, locale, source) == tuple(verified[name] for name in ("task", "locale", "source"))
        pos = lesson.page.positions
        end = pos.index(native.END, 2)
        q = Folio(tuple(pos[2:end]))
        p = Folio(tuple(pos[end + 2 : -2]))
        assert native.Page.query(q, passage=p) == lesson.page
        view = Draft(q, p, lesson.answer)
        raw = view.png()
        assert Draft.load(raw) == view
        out = root / f"page{k}.png"
        out.write_bytes(raw)
        cases.append(
            dict(
                source=source,
                task=task,
                locale=locale,
                start=lesson.start,
                actions=verified["actions"],
                sha256=sha(out),
            )
        )
    write(root / "plan.json", cases)
    return cases


@torch.inference_mode()
def reference(pen, root, slot, case):
    page = old.emit.external.page(case).page
    ink = Folio(tuple(x for x in page.positions if isinstance(x, Glyph)))
    assert page == native.Page.query(ink)
    (root / f"input{slot}.html").write_bytes(sheet(ink))

    def run(prefix, n):
        a = pen.writer.write(page, prefix=prefix, maximum=n, width=4096, cache=True, full=False)
        return a, dict(
            pixels=a.cells.strip_labels().fingerprint,
            stop=a.stop,
            operations=sign(a.trace()),
            steps=len(a.parts),
            boundaries=sign(native.boundary(a.parts)),
            cells=len(a.cells),
        )

    result, row = run((), 32)
    prefix = result.parts[:4]
    _, suffix = run(prefix, 16)
    return dict(question=ink.fingerprint, initial=row, kept=len(prefix), suffix=suffix)


def verify_output(actual, expected, folder):
    assert len(actual) == len(expected)
    for i, (observed, required) in enumerate(zip(actual, expected, strict=True)):
        assert observed.keys() == set(required) | {"draft", "continued"}
        assert all(observed[k] == v for k, v in required.items())
        for key, file in (("draft", "first.png"), ("continued", "resumed.png")):
            src = folder / str(i) / file
            assert sha(src) == observed[key]
            d = Draft.load(src.read_bytes())
            assert d.question.fingerprint == required["question"] and d.source is None
            if key == "draft":
                assert d.history.visual.fingerprint == required["initial"]["pixels"]
                assert sign(d.history.boundaries) == required["initial"]["boundaries"]
                prior = d.through(required["kept"])
            else:
                assert d.through(required["kept"]) == prior


def fresh(root, config):
    def invoke(name, options):
        body, wall = old.invoke(
            [
                "-c",
                old.BOOT + 'runpy.run_module("equisymbol.model",run_name="__main__")',
                "--weights",
                config["file"],
                "--sha256",
                config["pin"],
                "--pictures-only",
                "--output",
                name,
                *options,
            ],
            root,
        )
        folder = root / name
        report = read(folder / "result.json")
        assert report == json.loads(body) and report["draft"]["available"]
        for f, d in report["files"].items():
            assert sha(folder / f) == d
        assert (folder / "index.html").is_file()
        return report, dict(
            seconds=wall, record=sha(folder / "result.json"), draft=sha(folder / "draft.png")
        )

    first, a = invoke("command", ["--question-ink", "input0.html", "--maximum", "32"])
    count = min(4, len(first["suffix"]["boundaries"]["events"]))
    last, b = invoke(
        "continued", ["--draft", "command/draft.png", "--through", str(count), "--maximum", "16"]
    )
    for key, name in ((a, "first"), (b, "resumed")):
        assert key["draft"] == sha(root / config["arm"] / "0" / (name + ".png"))
    assert last["prior"]["events"] == count and first["weights"] == last["weights"] == config["pin"]
    return dict(question=a, draft=b)


def trial(root, name, cases, report, owner):
    pin = report["release"]
    source = old.src.LOCAL if name == "shared" else owner.engine.LOCAL
    weights = (source / name / "writer.safetensors").resolve(strict=True)
    identity = owner.validated(name, pin)
    assert sha(weights) == identity
    start = perf_counter()
    model, counts = owner.restore(name, pin, "cpu")
    expected = [reference(model, root, i, q) for i, q in enumerate(cases)]
    del model
    elapsed = perf_counter() - start
    config = dict(
        checkout=str(Path.cwd()),
        arm=name,
        file=str(weights),
        pin=identity,
        pages=len(cases),
        writer=counts["writer"],
        exercise=name == "guided",
    )
    write(root / "run.json", config)
    result, cold = old.invoke(["-c", old.BOOT + 'runpy.run_path("probe.py",run_name="__main__")'], root)
    checked = json.loads(result)
    dest = root / name
    verify_output(checked["cases"], expected, dest)
    observed = checked["inventory"]
    assert observed["camera"] == counts["camera"] and observed["writer"] == counts["writer"]
    assert observed["checkpoint"] == identity and not observed["projection_in_feedback"]
    assert observed["layout"] == ("small" if name in compact.VISUAL else "shared")
    if name == "guided":
        assert checked["views"]["draft"] == sha(dest / "mixed.png")
        assert checked["correction"]["exported"] == sha(dest / "exported.png")
        checked["command"] = fresh(root, config)
        shutil.copytree(root / "command", dest / "command")
        shutil.copytree(root / "continued", dest / "continued")
        # Retain the final local writer for the separately registered browser test.
        saved = dest / "export"
        metadata = authenticated(saved / "manifest.json", checked["correction"]["export"])
        for f, digest in metadata["files"].items():
            assert sha(saved / f) == digest
        shutil.rmtree(dest / "step-one")
        (saved / "course.safetensors").unlink()
    checked.update(
        reference_seconds=elapsed,
        isolated_seconds=cold,
        fit=pin,
        weight_bytes=weights.stat().st_size,
        ids=[r["id"] for r in cases],
        raw_files={str(k.relative_to(dest)): sha(k) for k in sorted(dest.rglob("*")) if k.is_file()},
    )
    write(dest / "check.json", checked)
    return checked


def run(base, earlier_future, small_seal, future_seal, lessons):
    start = perf_counter()
    cg = old.src.bounds(8, False)
    dest = PUBLIC / "result.json"
    archive = LOCAL / "results"
    if not __debug__ or sha(PUBLIC / "protocol.md") != RULE or dest.exists() or archive.exists():
        raise ValueError("Require one fresh registered delivery test")
    original, small, f, s, before = classes(base, earlier_future, small_seal, future_seal, lessons)
    docs = [
        OLD["base"],
        OLD["future"],
        compact.sealed(compact.EXTRA),
        future.sealed("translations"),
        replay.PUBLIC / "result.json",
    ]
    prereq = {str(p): sha(p) for p in docs}
    assert list(prereq.values()) == [base, earlier_future, small_seal, future_seal, lessons]
    assert old.pkg.VERSION == "0.9.0"
    with TemporaryDirectory(dir="/tmp") as work:
        root = Path(work).resolve()
        assert not root.is_relative_to(Path.cwd())
        inventory, wheel = old.package(root)
        shutil.copyfile(PROBE, root / "probe.py")
        examples = old.inputs(root, original)
        plan = lesson_images(root, before)
        checks = {}
        for arm in TRIALS:
            if arm in future.VISUAL:
                checks[arm] = trial(root, arm, original[:1], f[arm], future)
            else:
                first = [small[i] for i in (0, 1, 224, 225)]
                checks[arm] = trial(root, arm, first, s[arm], compact)
            print("verified", arm, len(checks[arm]["cases"]), flush=True)
        LOCAL.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=LOCAL) as private:
            stage = Path(private) / "results"
            stage.mkdir()
            for arm in TRIALS:
                shutil.copytree(root / arm, stage / arm)
                assert read(stage / arm / "check.json") == checks[arm]
                for name, pin in checks[arm]["raw_files"].items():
                    assert sha(stage / arm / name) == pin
            path = LOCAL / wheel.name
            if not path.exists():
                shutil.copyfile(wheel, path)
            assert sha(path) == inventory["digest"]
            stage.rename(archive)
    files = (
        PROBE,
        Path(__file__).relative_to(Path.cwd()),
        Path("research/check_ink_wheel.py"),
        Path("research/glyph_law/lessons/replay.py"),
        Path("build_ilm.py"),
        Path("pyproject.toml"),
        Path("requirements-ink.txt"),
        Path("equisymbol/model.py"),
        Path("tests/test_ilm_model.py"),
    )
    versions = {
        k: version(k) for k in ("torch", "numpy", "pillow", "safetensors", "scipy", "tokenizers")
    }
    result = dict(
        protocol=RULE,
        prerequisites=prereq,
        inventory=inventory,
        versions=versions,
        checks=checks,
        cases=examples,
        lessons=plan,
        bindings={str(k): sha(k) for k in files},
        resources=receipt(cg, start),
        cpu_stat=(cg / "cpu.stat").read_text(),
    )
    assert not result["resources"]["swap_bytes"] and result["resources"]["seconds"] < 5400
    write(dest, result)
    print("terminal", sha(dest), checks["guided"]["correction"]["improved"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
