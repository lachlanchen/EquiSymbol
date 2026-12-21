"""Reproduce the reader's non-cone Git checkout and compare the full file inventory."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
from research.visual_dialogue import common as c
from .distribute import SELECT, E, W


def run(pin):
    src = E / "standalone.json"
    receipt = c.read(src, pin)
    revision = receipt["commit"]
    key = SELECT.as_posix()
    with TemporaryDirectory(dir=W) as tmp:
        root = Path(tmp).resolve() / "reader"
        env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}

        def git(*args, directory=root, data=None):
            return subprocess.check_output(
                ["git", *args], cwd=directory, env=env, input=data
            )

        git(
            "clone",
            "-q",
            "--no-checkout",
            "--shared",
            str(Path.cwd()),
            str(root),
            directory=Path.cwd(),
        )
        patterns = git("show", revision + ":" + key)
        if c.digest(patterns) != receipt["files"][key]:
            raise ValueError("Path selection changed")
        git("sparse-checkout", "set", "--no-cone", "--stdin", data=patterns)
        git("checkout", "--quiet", "--detach", revision)
        actual = {
            p.relative_to(root).as_posix(): c.sha(p)
            for p in root.rglob("*")
            if p.is_file() and ".git" not in p.relative_to(root).parts
        }
        if actual != receipt["files"] or git("status", "--porcelain"):
            raise ValueError(
                "Unexpected sparse tree", sorted(set(actual) ^ set(receipt["files"]))
            )
        size = sum((root / p).stat().st_size for p in actual)
        if size != sum(receipt["logical_bytes"].values()):
            raise ValueError("Changed size")
        record = dict(
            inputs=c.pins([src, Path("research/reader_access/checkout.py"), SELECT]),
            commit=revision,
            files=len(actual),
            bytes=size,
            kind="Shared local Git objects. The working tree and Git index are independent. No download timed.",
            git=git("version").decode().strip(),
        )
        print(c.save(E / "checkout.json", record), size)


if __name__ == "__main__":
    run(sys.argv[1])
