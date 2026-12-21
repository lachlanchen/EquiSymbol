"""Run only the small checkout, without earlier local files or a second model.

Reuse the verified 8B snapshot. The installer and CLI execute as fresh,
serial processes. No browser state is read or written.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import os
import subprocess
import sys

from research.follow_ink import machine
from research.visual_dialogue import common as c
from research.reading_field import fetch

VERSION = "e5c0148f6537ffa59b2d22868b09770d73298bf7"
SMALL = Path("sightline-files.txt")
BASE = c.BASE / "sightline"
DEST = BASE / "install.json"
PAGE = BASE / "article.png"
ROOT = c.HOME / "sightline"


def list_files(text):
    paths = []
    for line in text.splitlines():
        path = Path(line.removeprefix("/"))
        if (
            not path.parts
            or str(path) != line[1:]
            or not line.startswith("/")
            or line.startswith("//")
            or ".." in path.parts
            or path.is_absolute()
            or path in paths
        ):
            raise ValueError("Use unique root-relative files")
        paths.append(path)
    if SMALL not in paths:
        raise ValueError("Include the file list")
    return paths


def copy_to(tmp):
    paths = list_files(SMALL.read_text())
    size = 0
    items = {}
    # Hash the files directly against git ls-tree. Hard links keep the large
    # optical and language-model assets on their original devices.
    lines = subprocess.check_output(
        ["git", "ls-tree", "-r", VERSION, "--", *map(str, paths)], text=True
    )
    tree = {
        name: rec.split()
        for rec, name in (line.split("\t", 1) for line in lines.splitlines())
    }
    for p in paths:
        if not p.is_file() or p.is_symlink():
            raise ValueError(f"Missing regular file {p}")
        n = p.stat().st_size
        if (
            tree[str(p)][2]
            != subprocess.check_output(
                ["git", "hash-object", str(p)], text=True
            ).strip()
        ):
            raise ValueError(f"Different release at {p}")
        size += n
        dst = tmp / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(p, dst)
        items[str(p)] = c.sha(dst)
    return dict(count=len(paths), size=size, files=items)


def run(root, module, *args):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"PYTHONPATH", "EQUISYMBOL_ILM_ROOT"}
    }
    env.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1"
    )
    start = perf_counter()
    command = [sys.executable, "-m", module, *args]
    line = subprocess.run(
        command, check=True, stdout=subprocess.PIPE, cwd=root, env=env, text=True
    )
    return dict(result=json.loads(line.stdout), seconds=perf_counter() - start)


def main(desk):
    tick = c.start()
    if DEST.exists():
        raise FileExistsError(DEST)
    lock = c.read(BASE / "desk.json", desk)
    bound = c.pins(
        [
            BASE / "desk.json",
            SMALL,
            Path(__file__).relative_to(Path.cwd()),
            "research/follow_ink/machine.py",
        ]
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as folder:
        tmp = Path(folder).resolve()
        origin = copy_to(tmp)
        assert not (tmp / ".local").exists()
        start = machine.sample(0)
        install = run(tmp, "equisymbol.setup_sightline")
        print("setup", install, flush=True)
        assert install["result"]["alphabet"] == "linked"
        from_model = tmp / ".local/multimodal/base/tokenizer.json"
        assert from_model.samefile(fetch.SOURCE / "tokenizer.json")
        assert list((tmp / ".local/multimodal/base").iterdir()) == [from_model]
        args = [
            "--sight",
            "--view",
            "full2560",
            "--page",
            str(PAGE),
            "--text",
            lock["rows"]["table"]["query"],
            "--limit",
            "192",
            "--out",
            "reply",
        ]
        ready = machine.sample(0)
        result = run(tmp, "equisymbol.sightline", *args)
        finish = machine.sample(0)
        path = tmp / "reply"
        meta = json.loads((path / "reply.json").read_bytes())
        c.verify(origin["files"])
        for name, digest in meta["files"].items():
            assert (path / name).resolve().is_relative_to(path)
            c.check(path / name, digest)
        compare = lock["rows"]["table"]
        good = dict(
            source=meta["files"]["page.png"] == lock["files"]["table/page.png"],
            request=meta["files"]["question.png"]
            == lock["files"]["table/question.png"],
            stream=meta["files"]["answer.eqg"] == compare["downloaded"]["stream"],
            picture=meta["files"]["answer.png"] == compare["downloaded"]["png"],
            response=meta["answer"] == compare["answer"],
        )
        record = dict(
            version=VERSION,
            bindings=bound,
            subset=origin,
            setup=install,
            cli=result,
            arguments=args,
            peer=desk,
            reply=meta,
            comparisons=good,
            exact=all(good.values()),
            samples=[start, ready, finish],
            total_joules=machine.consumed(start, finish),
            CLI_joules=machine.consumed(ready, finish),
        )
    record.update(cost=c.cost(tick))
    print(c.save(DEST, record), good, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
