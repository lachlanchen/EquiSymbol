"""Verify downloaded glyphs, the resolver, the forecasts and a picture reply on a clean checkout."""

from __future__ import annotations
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image

from research.reading_edition import install as old
from research.sightline import checkout
from research.visual_dialogue import common as c
from research.vision_paths import gpu_lock
from equisymbol import ilm_memory as app, space_glyphs
from equisymbol.visual_dialogue import reading, print_run
from . import release, study as s, visit

VISITOR = Path("research/reading_edition/visit.py")
PICTURES = Path("evidence/stream-v1/reading-edition/kit/collection.eqg")
FOLLOW = "Which marks repeat? Describe only what you see."


def sparse(root):
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    files = checkout.list_files(release.LIST.read_text())
    assert release.LIST in files
    assert release.installation() == release.LIST.read_bytes()
    assert all(f.is_file() and not f.is_symlink() for f in files)
    head = git("rev-parse", "HEAD")
    names = list(map(str, files))
    tree = {
        path: line.split()[2]
        for line, path in (
            r.split("\t", 1)
            for r in git("ls-tree", "-r", head, "--", *names).splitlines()
        )
    }
    assert len(names) == len(tree)
    assert [tree[k] for k in names] == git("hash-object", "--", *names).splitlines()
    for path in files:
        dst = root / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(path, dst)
    return dict(
        commit=head, count=len(files), bytes=sum(k.stat().st_size for k in files)
    ), c.pins(files)


def verify(folder, cli):
    cmd = json.loads((folder / "cli" / "reply.json").read_text())
    report = json.loads((folder / "browser.json").read_text())
    cases = report["cases"]
    line = cases["line"]
    assert report["checks"]["restored"] and report["port_closed"]
    assert report["checks"]["same_glyphs"] and report["checks"]["entries"] == len(cases)
    assert all(k in cases for k in app.EXTRA)
    for k in ("text", "complete", "stop"):
        assert cli[k] == cmd[k] == line[k]
    assert cmd["writer"] == cli["writer"] == "line"
    assert cmd["query"]["selection"] == line["selection"]
    assert cmd["files"]["answer.eqg"] == line["packet_sha256"]
    assert cmd["files"]["answer.png"] == line["proof_sha256"]
    assert space_glyphs.unpack(folder / "cli") == (folder / "line.eqg").read_bytes()
    assert "from-print" in cases
    assert (
        cmd["system"]["components"]["plane"] + cmd["system"]["components"]["forecast"]
        == 86017
    )
    result = json.loads((folder / "mixed" / "answer.json").read_text())
    for path, data in (("cli", cmd), ("mixed", result)):
        base = folder / path
        for name, h in data["files"].items():
            assert c.sha(base / name) == h
        saved = reading.opaque((base / "answer.eqg").read_bytes())
        with Image.open(base / "answer.png") as img:
            assert (
                print_run.recover(
                    img, data["answer_boxes" if path == "mixed" else "boxes"]
                )
                == saved
            )
    prefix = reading.opaque(PICTURES.read_bytes())
    tail = reading.opaque((folder / "mixed" / "words.eqg").read_bytes())
    assert prefix.cells + tail.cells == saved.cells
    assert (folder / "mixed" / "prefix.eqg").read_bytes() == PICTURES.read_bytes()
    hashes = {
        str(f.relative_to(folder)): c.sha(f)
        for f in sorted(folder.rglob("*"))
        if f.is_file()
    }
    for key, record in cases.items():
        assert hashes[key + ".eqg"] == record["packet_sha256"]
        assert hashes[key + "-proof.png"] == record["proof_sha256"]
        if record.get("size"):
            assert (
                space_glyphs.unpack(folder / (key + "-paragraph"))
                == (folder / (key + ".eqg")).read_bytes()
            )
    return dict(
        browser=report,
        cli=cli,
        files=hashes,
        mixed=dict(
            prefix=len(prefix),
            question=FOLLOW,
            text=result["words"]["text"],
            stop=result["words"]["stop"],
            complete=result["complete"],
            response_cells=len(tail),
            positions=result["positions"],
            same_prefix=True,
        ),
    )


def main(pin):
    t = s.begin("browser", True)
    record = s.read("package", pin)
    assert record["card"] == app.RELEASE and record["listing"] == c.sha(release.LIST)
    links = s.bind(
        s.path("package"),
        s.R / "install.py",
        s.R / "visit.py",
        s.R / "release.py",
        VISITOR,
        "research/reading_edition/install.py",
        "research/sightline/checkout.py",
        "research/follow_ink/machine.py",
        "research/vision_paths.py",
        PICTURES,
    )
    os.umask(0o077)
    steps = {}
    final = s.W / "browser"
    if final.exists():
        raise FileExistsError(final)
    with gpu_lock().open("a+") as lock, TemporaryDirectory(dir=s.W) as staging:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root = Path(staging).resolve()
        tree = root / "release"
        folder = root / "results"
        folder.mkdir()
        bundle, pins = sparse(tree)
        links |= pins
        print("clean copy", bundle, flush=True)
        assert not (tree / ".local").exists()
        with old.measure(steps, "setup"):
            setup = checkout.run(tree, "equisymbol.setup_sightline")
            assert setup["result"]["alphabet"] == "linked"
        try:
            with old.measure(steps, "line"):
                cli = checkout.run(
                    tree,
                    "equisymbol.ilm_memory",
                    "--ask",
                    visit.ASK,
                    "--arm",
                    "line",
                    "--out",
                    str(folder / "cli"),
                )
            env = dict(
                os.environ,
                PYTHONDONTWRITEBYTECODE="1",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
            )
            for k in ("PYTHONPATH", "EQUISYMBOL_ILM_ROOT"):
                env.pop(k, None)
            with old.measure(steps, "mixed"):
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "equisymbol.visible_prefix",
                        "--glyphs",
                        str(PICTURES.resolve()),
                        "--ask",
                        FOLLOW,
                        "--out",
                        str(folder / "mixed"),
                    ],
                    check=True,
                    cwd=tree,
                    env=env,
                    timeout=720,
                    stdout=subprocess.PIPE,
                )
            os.link(s.R / "visit.py", tree / "visitor.py")
            os.link(VISITOR, tree / "baseline.py")
            with old.measure(steps, "browser"):
                subprocess.run(
                    [sys.executable, "-u", "visitor.py", str(folder)],
                    cwd=tree,
                    env=env,
                    check=True,
                    timeout=2500,
                )
            outcome = verify(folder, cli["result"])
            c.verify(links)
        except BaseException:
            folder.rename(s.W / ("browser-interrupted-" + os.environ["INVOCATION_ID"]))
            raise
        folder.rename(final)
    s.publish(
        "browser",
        t,
        links,
        package=pin,
        installation=bundle,
        intervals=steps,
        **outcome,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
