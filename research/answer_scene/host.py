"""Build and exercise only the individually downloadable modules."""

from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import os
import sys
from time import perf_counter
from research.follow_ink import machine
from research.sightline import checkout
from . import study as s
from .study import c


def install(root):
    paths = checkout.list_files(s.LIST.read_text())
    assert all(
        not f.is_relative_to(s.A) and not f.is_relative_to(s.R) and not f.is_absolute()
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
    assert (
        set(wanted) == set(tree)
        and [tree[k] for k in wanted] == git("hash-object", "--", *wanted).splitlines()
    )
    for f in paths:
        assert f.is_file() and not f.is_symlink()
        dst = root / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(f, dst)
    return dict(
        commit=head,
        count=len(paths),
        bytes=sum(f.stat().st_size for f in paths),
        files=c.pins(paths),
    )


def verify(folder, stage, tasks):
    raw = c.sha(folder / "run.json")
    rec = c.read(folder / "run.json", raw)
    keys = {item["key"] for item in tasks}
    assert rec["about"]["components"]["bilingual_eye"] == 16080202
    assert rec["about"]["parameters"] == sum(rec["about"]["components"].values())
    assert rec["peak_reserved"] < 24 * (1 << 30)
    if stage == "browser":
        assert set(rec["cases"]) == keys and rec["port_closed"]
        assert set(rec["screens"]) == keys | {"ordinary"} and len(
            rec["downloads"]
        ) == 5 * len(keys)
        for k, sha in rec["screens"].items():
            c.check(folder / "output" / ("screen-" + k + ".png"), sha)
        for k, sha in rec["downloads"].items():
            c.check(folder / "output" / k, sha)
        return raw, dict(
            downloads=len(rec["downloads"]),
            screens=len(rec["screens"]),
            calls=len(keys) + 1,
        )
    assert len(keys) == 56 and set(rec["jobs"]) == keys | {
        "pixels",
        "stream",
        "tokens",
        "again",
        "ordinary",
    }
    files = 0
    for tag, job in rec["jobs"].items():
        assert tag == job["path"]
        loc = folder / "output" / tag
        reply = c.read(loc / "reply.json", job["manifest"])
        assert reply["files"]["answer.eqg"] == job["answer"]
        if tag != "ordinary":
            assert reply["mode"] == "evidence" and "evidence.eqg" in reply["files"]
        for name, sha in reply["files"].items():
            c.check(loc / name, sha)
            files += 1
    return raw, dict(
        calls=len(rec["jobs"]), files=files, examples=len(keys) - 32, private=32
    )


def main(stage, plan, first, second, *ref):
    t = s.start(stage, True)
    final = s.W / stage
    if final.exists():
        raise FileExistsError(final)
    if plan != s.PLAN:
        raise ValueError("Different protocol")
    rows, keep, _, _, examples, images, b = s.cohort(first, second)
    assert len(rows) == 4525
    b |= c.pins(
        [
            s.R / "host.py",
            s.R / "operate.py",
            "research/sightline/checkout.py",
            "research/follow_ink/machine.py",
        ]
    )
    if stage == "browser":
        _, bb = s.load("check", ref[0])
        b |= bb | c.pins([s.R / "navigate.py"])
    else:
        assert stage == "replay" and not ref
    os.umask(0o077)
    s.W.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=s.W) as tmp:
        tree = Path(tmp).resolve() / "release"
        folder = tree.parent / "instance"
        folder.mkdir()
        bundle = install(tree)
        b |= bundle["files"]
        tasks = s.stage_inputs(folder, stage, keep, examples, images)
        for name in ["operate", "navigate"] if stage == "browser" else ["operate"]:
            os.link(s.R / (name + ".py"), tree / (name + ".py"))
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        for key in ("EQUISYMBOL_ILM_ROOT", "PYTHONPATH"):
            env.pop(key, None)
        first_obs = machine.sample(0)
        setup = checkout.run(tree, "equisymbol.setup_sightline")
        assert setup["result"]["alphabet"] == "linked"
        start = perf_counter()
        before = machine.sample(0)
        try:
            subprocess.run(
                [sys.executable, "-u", "operate.py", str(folder), stage],
                cwd=tree,
                env=env,
                check=True,
                timeout=3300,
            )
        except BaseException:
            folder.rename(s.W / (stage + "-interrupted-" + os.environ["INVOCATION_ID"]))
            raise
        after = machine.sample(0)
        elapsed = perf_counter() - start
        raw, counts = verify(folder, stage, tasks)
        rec = c.read(folder / "run.json", raw)
        folder.rename(final)
    c.check(final / "run.json", raw)
    details = {
        k: rec[k]
        for k in (
            "peak_allocated",
            "peak_reserved",
            "restore_s",
            "installed_s",
            "about",
        )
    }
    s.save(
        stage,
        t,
        b,
        ledger=raw,
        timing=details,
        population=counts,
        package={k: v for k, v in bundle.items() if k != "files"},
        dependencies=[first, second],
        plan=plan,
        installation=setup,
        process_s=elapsed,
        whole_board_j=machine.consumed(before, after),
        gpu=[first_obs, before, after],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
