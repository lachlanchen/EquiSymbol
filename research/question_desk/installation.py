"""Isolate one reader, rerun all paired browser inputs and enumerate the weights."""

from __future__ import annotations

from time import perf_counter
import os
from pathlib import Path
import shutil
import site
import subprocess
import sys
from tempfile import TemporaryDirectory

from research.visual_dialogue import common as c
from . import install as fit
from .start import digest, validate

PUB = fit.PUB
ROOT = fit.ROOT
LOCAL = c.HOME / "question-desk"
DESK = PUB / "desk"
PLAN = "dba8b048f2f421e21fd28263ea6abf41cf9a6194712d0ab1d70cb317a30161ea"
DEPLOY = LOCAL.resolve() / "native"
OLD = c.BASE / "reopened-answers/desktop.eqg"


def project():
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "equisymbol", "radial"], text=True
    ).split("\0")
    return [f for f in files if f.endswith((".py", ".cpp"))] + list(fit.PRINT_LAYOUT)


def invoke(folder, label, *args, reject=False):
    home = folder / "home"
    home.mkdir(mode=0o700, exist_ok=True)
    env = dict(
        HOME=str(home),
        EQUISYMBOL_SITE_PACKAGES=site.getusersitepackages(),
        PATH="/usr/bin:/bin",
        LANG="C.UTF-8",
        PYTHONDONTWRITEBYTECODE="1",
        CUDA_VISIBLE_DEVICES="-1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        RAYON_NUM_THREADS="1",
        TMPDIR=str(home),
    )
    start = perf_counter()
    proc = subprocess.run(
        [sys.executable, "-IB", *args],
        env=env,
        cwd=folder,
        timeout=450,
        capture_output=True,
    )
    duration = perf_counter() - start
    (folder / (label + ".stdout")).write_bytes(proc.stdout)
    (folder / (label + ".stderr")).write_bytes(proc.stderr)
    if bool(proc.returncode) != reject:
        raise RuntimeError(label + "\n" + proc.stderr.decode(errors="replace")[-2950:])
    return duration


def prepare(d, doc):
    d.mkdir(mode=0o700)
    inputs = c.read(
        PUB / "eclipses.json",
        doc["bindings"]["evidence/stream-v1/question-desk/eclipses.json"],
    )
    tasks = {}
    for k in doc["rows"]["desktop"]:
        lang, mode, event = k.split("-")
        p = inputs[lang]
        n = ("solar", "lunar").index(event)
        row = dict(
            front=p["sources"][n],
            prompt=p["ask"][n],
            next=p["second"],
            pre=p["before"],
            post=p["after"],
        )
        if mode == "print":
            for x, s in [("front", "first"), ("prompt", "ask"), ("next", "second")]:
                f = f"{k}-{s}.png"
                loc = "inputs/" + f
                shutil.copyfile(c.check(DESK / loc, doc["files"][loc]), d / f)
                row[x] = f
        tasks[k] = row
    assert len(tasks) == 8
    (d / "pages.json").write_bytes(fit.encode(tasks))
    shutil.copyfile(c.check(OLD, doc["bindings"][str(OLD)]), d / "form.eqg")
    shutil.copyfile(fit.HERE / "probe.py", d / "probe.py")


def probe(folder, bundle, record):
    prepare(folder, record)
    wall = invoke(
        folder,
        "probe",
        "probe.py",
        bundle,
        folder.parent,
        ROOT,
        ROOT.parent / "ImagizedLanguageModel",
    )
    r = c.read(folder / "observed.json")
    assert r["forms"] == record["drawings"]["desktop"]
    assert set(r["rows"]) == set(record["scores"]) and r["blocked"] == []
    for k, x in r["rows"].items():
        old = record["rows"]["desktop"][k]
        for stage in ("first", "second"):
            p, v = x[stage], old[stage]
            if v is None:
                assert p is None
            else:
                assert p == dict(
                    page=v["observed_page"],
                    query=v["observed_query"],
                    action=v["action"],
                    packet=v["packet"],
                    png=v["png"],
                )
        if old["second"]:
            assert (
                x["insert"]["answer"] == old["first"]["packet"]
                and x["insert"]["question"] == old["second"]["query"]
            )
    assert (
        r["arrays"]["parameters"]["answer"]["elements"]
        == c.read(ROOT / fit.INDEX, fit.PIN)["trainable"]
    )
    r["wall_s"] = wall
    return r


def command(folder, bundle, data):
    """Reopen the first photographed response on a new page from a separate process."""
    label = next(
        k for k, v in data["rows"].items() if "-print-" in k and v["first"]["packet"]
    )
    t = c.read(folder / "pages.json")[label]
    wall = invoke(
        folder,
        "cli",
        bundle,
        "ask",
        "--page-file",
        t["next"],
        "--reuse",
        label + ".eqg",
        "--before",
        t["pre"],
        "--after",
        t["post"],
        "--out",
        "fresh",
    )
    r = data["rows"][label]["second"]
    assert r is not None
    p = folder / "fresh"
    rec = c.read(p / "record.json")
    for name in ["page", "question", "answer"]:
        key = {"page": "page", "question": "query", "answer": "packet"}[name]
        if r[key] is not None:
            c.check(p / (name + ".eqg"), r[key])
    if r["png"]:
        c.check(p / "answer.png", r["png"])
    assert (
        rec["insert"] == data["rows"][label]["insert"] and rec["action"] == r["action"]
    )
    return dict(name=label, files=rec["files"], wall_s=wall)


def main(pin, cli):
    if not __debug__:
        raise ValueError("Assertions required")
    start = c.start()
    os.umask(0o077)
    assert (
        not DEPLOY.is_symlink()
        and not (PUB / "installation.json").exists()
        and not (PUB / "inventory.json").exists()
    )
    doc = c.read(DESK / "result.json", pin)
    term = c.read(DESK / "command.json", cli)
    assert doc["verified"] and term["verified"] and term["browser"] == pin
    c.verify(term["bindings"])
    c.verify(doc["bindings"])
    files = c.pins(
        [
            p.relative_to(ROOT)
            for p in [
                c.check(PUB / "deployment.md", PLAN),
                fit.HERE / "start.py",
                fit.HERE / "probe.py",
                fit.HERE / "install.py",
                Path(__file__).resolve(),
            ]
        ]
    )
    with TemporaryDirectory(dir=LOCAL.resolve()) as temp:
        temp = Path(temp)
        full = temp / "all"
        fit.install(full, fit.portfolio(project()))
        original = probe(temp / "all-pages", full, doc)
        print(
            "Discovery", len(original["code"]), original["arrays"]["total"], flush=True
        )
        material = fit.portfolio(
            [name for name in original["code"] if name != "__main__.py"]
        )
        inventory = temp / "inventory.json"
        inventory.write_bytes(fit.encode(material))
        stamp = digest(inventory)
        selected = temp / "isolated"
        assert fit.from_receipt(selected, inventory, stamp) == stamp
        target = temp / "isolated-pages"
        chosen = probe(target, selected, doc)
        assert (
            chosen["code"] == original["code"]
            and chosen["arrays"] == original["arrays"]
        )
        assert chosen["forms"] == original["forms"]
        call = command(target, selected, chosen)
        assert validate(selected) == material
        for name, r in material["files"].items():
            if r["asset"]:
                assert (selected / name).samefile(ROOT / r["source"])
        # Damage only a disposable copy of program text. No data or hard link is touched.
        extra = selected / "equisymbol/day/linked_run.py"
        assert not extra.samefile(ROOT / "equisymbol/day/linked_run.py")
        original_bytes = extra.read_bytes()
        extra.write_bytes(original_bytes + b"\n")
        invoke(target, "bad", selected, "--check", reject=True)
        assert b"Missing or changed component" in (target / "bad.stderr").read_bytes()
        extra.write_bytes(original_bytes)
        assert validate(selected) == material
        invoke(target, "ok", selected, "--check")
        assert stamp.encode() in (target / "ok.stdout").read_bytes()
        assert c.pins(list(files)) == files
        totals = {
            k: sum(v["bytes"] for v in material["files"].values() if v["asset"] == flag)
            for k, flag in (("data", True), ("code", False))
        }
        size = sum(totals.values()) + inventory.stat().st_size
        assert size == sum(p.stat().st_size for p in selected.rglob("*") if p.is_file())
        usage = c.cost(start)
        assert (
            usage["wall_s"] < 1800
            and not int(usage["memory.swap.peak"])
            and int(usage["memory.max"]) <= 7 << 30
        )
        receipt = dict(
            browser=pin,
            command=cli,
            inventory=stamp,
            bindings=files,
            bytes=dict(**totals, all=size, inventory=inventory.stat().st_size),
            reopened=call,
            worker=chosen,
            coordinator=usage,
            modified_code_rejected=True,
            verified=True,
        )
        relocated = temp / "moved"
        selected.rename(relocated)
        assert validate(relocated) == material
        invoke(target, "moved", relocated, "--check")
        assert stamp.encode() in (target / "moved.stdout").read_bytes()
        if not DEPLOY.exists() and not DEPLOY.is_symlink():
            relocated.rename(DEPLOY)
        assert not DEPLOY.is_symlink() and validate(DEPLOY) == material
        assert digest(DEPLOY / "inventory.json") == stamp
        invoke(target, "installed", DEPLOY, "--check")
        assert stamp.encode() in (target / "installed.stdout").read_bytes()
        (PUB / "inventory.json").write_bytes(inventory.read_bytes())
        print(stamp, c.save(PUB / "installation.json", receipt))


if __name__ == "__main__":
    main(*sys.argv[1:])
