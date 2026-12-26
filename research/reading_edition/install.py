"""Verify a fresh standalone release, CLI and browser against public cases."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import fcntl
import os
import json
import subprocess
import sys

from research.vision_paths import gpu_lock
from research.follow_ink import machine
from research.sightline import checkout
from . import study as s
from .study import c
from .visit import ASK


def release(root):
    paths = s.install()
    assert all(
        (not f.is_relative_to(s.A) or f in {s.A / "protocol.md", s.A / "usage.md"})
        and not f.is_relative_to(s.R)
        and not f.is_absolute()
        and ".." not in f.parts
        for f in paths
    )
    wanted = list(map(str, paths))

    def git(*params):
        return subprocess.check_output(["git", *params], text=True)

    head = git("rev-parse", "HEAD").strip()
    tree = {
        name: meta.split()[2]
        for meta, name in (
            x.split("\t", 1)
            for x in git("ls-tree", "-r", head, "--", *wanted).splitlines()
        )
    }
    assert set(wanted) == set(tree)
    assert [tree[k] for k in wanted] == git("hash-object", "--", *wanted).splitlines()
    for f in paths:
        dst = root / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(f, dst)
    return dict(
        commit=head, count=len(paths), bytes=sum(f.stat().st_size for f in paths)
    ), c.pins(paths)


@contextmanager
def measure(results, key):
    before = machine.sample(0)
    t = perf_counter()
    yield
    elapsed = perf_counter() - t
    after = machine.sample(0)
    results[key] = dict(
        first=before,
        last=after,
        wall_s=elapsed,
        whole_board_j=machine.consumed(before, after),
    )
    print("elapsed", key, round(elapsed, 3), flush=True)


def compare(folder, returned):
    report = json.loads((folder / "browser.json").read_bytes())
    cmd = json.loads((folder / "cli" / "reply.json").read_bytes())
    for name, h in cmd["files"].items():
        assert c.sha(folder / "cli" / name) == h
    assert set(returned["files"]) == set(cmd["files"])
    typed = report["cases"]["typed"]
    assert typed["question"] == ASK
    assert typed["packet_sha256"] == cmd["files"]["answer.eqg"]
    assert typed["proof_sha256"] == cmd["files"]["answer.png"]
    for attr in ("text", "complete", "stop"):
        assert typed[attr] == returned[attr] == cmd[attr]
    assert report["port_closed"] and report["checks"]["identical_questions"]
    files = {
        str(p.relative_to(folder)): c.sha(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }
    for tag, out in report["cases"].items():
        if "packet_sha256" in out:
            assert files[tag + ".eqg"] == out["packet_sha256"]
            assert files[tag + "-proof.png"] == out["proof_sha256"]
    return dict(
        cli=dict(
            ask=ASK,
            answer=cmd["text"],
            complete=cmd["complete"],
            stop=cmd["stop"],
            packet=typed["packet_sha256"],
            same_png=True,
        ),
        browser=report,
        files=files,
    )


def main():
    start = s.begin("browser", True)
    bound = s.bind(
        s.R / "visit.py",
        s.R / "install.py",
        "research/sightline/checkout.py",
        "research/vision_paths.py",
    )
    os.umask(0o077)
    details = {}
    final = s.W / "browser"
    if final.exists():
        raise FileExistsError(final)
    # A downloaded product has its own local lock. Retain the workstation
    # reservation across both fresh processes without giving it our checkout.
    with gpu_lock().open("a+") as lock, TemporaryDirectory(dir=s.W) as staging:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root = Path(staging).resolve()
        tree = root / "release"
        folder = root / "actual"
        folder.mkdir()
        bundle, pins = release(tree)
        bound |= pins
        print("public checkout", bundle, flush=True)
        assert not (tree / ".local").exists()
        with measure(details, "setup"):
            setup = checkout.run(tree, "equisymbol.setup_sightline")
            assert setup["result"]["alphabet"] == "linked"
        try:
            with measure(details, "command"):
                cli = checkout.run(
                    tree,
                    "equisymbol.ilm_reader",
                    "--ask",
                    ASK,
                    "--out",
                    str(folder / "cli"),
                )
            os.link(s.R / "visit.py", tree / "visit.py")
            env = dict(
                os.environ,
                PYTHONDONTWRITEBYTECODE="1",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
            )
            for key in ("PYTHONPATH", "EQUISYMBOL_ILM_ROOT"):
                env.pop(key, None)
            with measure(details, "browser"):
                subprocess.run(
                    [sys.executable, "-u", "visit.py", str(folder)],
                    cwd=tree,
                    env=env,
                    check=True,
                    timeout=3300,
                )
            outcome = compare(folder, cli["result"])
            c.verify(bound)
        except BaseException:
            folder.rename(s.W / ("browser-interrupted-" + os.environ["INVOCATION_ID"]))
            raise
        folder.rename(final)
    s.publish(
        "browser", start, bound, installation=bundle, intervals=details, **outcome
    )


if __name__ == "__main__":
    main()
