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


def install(root, policy=None):
    paths = checkout.list_files(s.LIST.read_text())
    if policy:
        file = s.FOLDER / "full.json"
        c.check(file, policy)
        paths.append(file)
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


def dependencies(stage, plan, first, second):
    base = s.pages() | c.pins(
        [
            s.R / "host.py",
            s.R / "operate.py",
            "research/sightline/checkout.py",
            "research/follow_ink/machine.py",
        ]
    )
    if plan != s.PLAN:
        raise ValueError("Wrong fixed examples")
    if stage == "fixed":
        if second != "-":
            raise ValueError("The fixed version has no policy")
        addr = c.BASE / "shared-reader/result.json"
        prior = c.read(addr, first)
        if prior["tasks"] != 608:
            raise ValueError("Incomplete previous verification")
        return None, base | {str(addr): first}
    if stage == "browser":
        _, b = s.load("result", first)
        if second != "-":
            raise ValueError("Compare the public baseline interface")
        return None, base | b | c.pins([s.R / "navigate.py"])
    if stage != "adaptive":
        raise ValueError(stage)
    _, b = s.load("result", first)
    key = c.BASE / "visual-reconsideration/recount.json"
    rec = c.read(key, second)
    c.verify(rec["bindings"])
    ck = key.parent / "fit.json"
    fit = c.read(ck, rec["bindings"][str(ck)])
    return fit["files"]["full"], base | b | {str(key): second, str(ck): c.sha(ck)}


def stage_inputs(stage, root):
    asks, opts = s.rows()
    for name in s.ORDER:
        os.link(s.A / "sources" / (name + ".png"), root / (name + ".png"))
    c.save(root / "requests.json", asks)
    if stage in ("fixed", "browser"):
        c.save(root / "options.json", opts)


def verify(directory, stage):
    f = directory / "run.json"
    rec = c.read(f)
    if (
        rec["peak_allocated"] > 22 << 30
        or not rec["about"]["parameters"] > 8_000_000_000
    ):
        raise ValueError("Unexpected backbone or peak memory")
    if stage == "browser":
        return c.sha(f), dict(
            port_closed=rec["port_closed"], screens=len(rec["screens"])
        )
    ids = ["%02d" % x for x in range(1, 17)]
    modes = (
        ["first", "detail", "different", "printed", "conventional", "crossed"]
        if stage == "fixed"
        else ["adaptive"]
    )
    checks = (
        ["tokens", "glyphs", "picture", "placed", "anonymous"]
        if stage == "fixed"
        else []
    )
    if stage == "fixed":
        free = c.read(directory / "free.json", rec["free_seal"])
        assert free[0] == {i: {k: rec["issued"][i][k] for k in modes[:3]} for i in ids}
        assert free[1] == {k: v for k, v in rec["checks"].items() if k != "anonymous"}
    assert sorted(rec["issued"]) == ids and set(rec["plain"]) == {"before", "after"}
    assert all(set(row) == set(modes) for row in rec["issued"].values())
    assert set(checks) <= set(rec["checks"]) <= set(checks + ["again"])
    nodes = (
        list(rec["plain"].values())
        + list(rec["checks"].values())
        + [v for row in rec["issued"].values() for v in row.values()]
    )
    records = [v["path"] for v in nodes]
    assert len(records) == len(set(records))
    files = 0
    for job in nodes:
        loc = directory / "output" / job["path"]
        reply = c.read(loc / "reply.json", job["manifest"])
        assert reply["files"]["answer.eqg"] == job["answer"]
        for name, sha in reply["files"].items():
            c.check(loc / name, sha)
            files += 1
    return c.sha(f), dict(
        calls=len(nodes), files=files, presentations=modes, requests=len(ids)
    )


def main(stage, plan, first, second):
    t = s.start(stage, True)
    final = s.W / stage
    if final.exists():
        raise FileExistsError(final)
    policy, b = dependencies(stage, plan, first, second)
    os.umask(0o077)
    s.W.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=s.W) as tmp:
        tree = Path(tmp).resolve() / "release"
        folder = tree.parent / "instance"
        folder.mkdir()
        bundle = install(tree, policy)
        b |= bundle["files"]
        stage_inputs(stage, folder)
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
                [sys.executable, "-u", "operate.py", str(folder), stage, policy or "-"],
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
        raw, counts = verify(folder, stage)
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
        policy=policy,
        installation=setup,
        process_s=elapsed,
        whole_board_j=machine.consumed(before, after),
        gpu=[first_obs, before, after],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
