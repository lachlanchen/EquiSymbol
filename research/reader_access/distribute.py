"""Select an inference-only Git checkout. Verify it with ordinary reader commands."""

from __future__ import annotations
import argparse
import fcntl
import stat
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from research.public_reader import assemble as dist
from research.visual_dialogue import common as c

E = c.BASE / "reader-access"
W = c.HOME / "reader-access"
RULE = E / "distribution.md"
SELECT = Path("reader-files.txt")
EXTRA = (
    SELECT.as_posix(),
    "requirements-reader.txt",
    "READING.md",
    "equisymbol/on_page.py",
    "models/glyph-stream/print-choice/selector.npz",
    "equisymbol/visual_dialogue/lookback.py",
    *(
        "models/glyph-stream/follow-ink/" + f
        for f in ("reader.safetensors", "fit.json")
    ),
)

# Run in the clean checkout without the training tree on sys.path.
BROWSER = """
from contextlib import closing
from hashlib import sha256
from http.client import HTTPConnection
from threading import Thread
from types import SimpleNamespace
import sys, json
from pathlib import Path

from equisymbol import page_room, on_page

assets={}
with page_room.Room(0, SimpleNamespace(books=None,model=None,camera=None)) as server:
    worker = Thread(target=server.serve_forever)
    worker.start()
    try:
        for page in ("/", "/read.css", "/read.js", "/insert.js", "/insert.css",
                     "/examples/train-page-0.png", "/examples/train-page-1.png"):
            with closing(HTTPConnection("127.0.0.1",server.server_port,timeout=10)) as client:
                client.request("GET",page)
                answer = client.getresponse()
                data = answer.read()
                if answer.status != 200 or not data:
                    raise RuntimeError(page)
                assets[page]=sha256(data).hexdigest()
    finally:
        server.shutdown()
        worker.join()
for k,v in tuple(sys.modules.items()):
    if k.partition(".")[0] in ("equisymbol", "radial", "research") and getattr(v, "__file__", None):
        Path(v.__file__).resolve().relative_to(Path.cwd())
print(json.dumps(assets))
"""


def choose(commit):
    dist.PUBLIC = commit
    dist.STATIC = tuple(dict.fromkeys(dist.STATIC + EXTRA))
    code = dist.entries()
    missing = set(EXTRA) - set(code) - {SELECT.as_posix()}
    if missing:
        raise FileNotFoundError(str(missing))
    return "".join("/" + f + "\n" for f in dist.files(code))


def clean(commit, folder):
    wanted = choose(commit)
    if (
        SELECT.read_text() != wanted
        or dist.git("show", f"{commit}:{SELECT}") != wanted.encode()
    ):
        raise ValueError("The public selection changed")
    dist.BOX = folder
    # Read blobs through Git, hardlink unchanged model assets.
    by_name, counts = dist.extract()
    if set(by_name) != {s[1:] for s in wanted.splitlines()}:
        raise ValueError("The deployed paths changed")
    return by_name, counts


def browser():
    call = subprocess.run(
        [dist.sys.executable, "-B", "-c", BROWSER],
        env=dist.environment(),
        cwd=dist.BOX,
        stdout=subprocess.PIPE,
        check=True,
        timeout=90,
    )
    return json.loads(call.stdout.splitlines()[-1])


DEFAULT_QUESTION = "Translate into Chinese. Answer with the translation alone. The bridge opens at noon."
DEFAULT = """
import json, sys
from pathlib import Path
from time import perf_counter
from equisymbol.reading import open_reader

start = perf_counter()
with open_reader() as reader:
    ready = perf_counter()
    reply = reader.read(sys.argv[1], limit=32)
    finished = perf_counter()
    if reply.about['edition'] != 'public' or reply.about['device'] != 'cpu' or reply.turn.page is not None:
        raise ValueError("Opening the reader with no options requires the public CPU edition and text alone")
    saved = reply.save(Path(sys.argv[2]))
    if reader.ingest(reply.glyphs).assets()['glyphs.eqg'] != reply.glyphs.payload:
        raise ValueError("The marks changed on re-entry")
for name, module in tuple(sys.modules.items()):
    if name.partition('.')[0] in ('equisymbol', 'radial', 'research') and getattr(module, '__file__', None):
        Path(module.__file__).resolve().relative_to(Path.cwd())
print(json.dumps(dict(edition=reply.about['edition'], device=reply.about['device'],
                      load_s=ready-start, answer_s=finished-ready,
                      output=reply.text, completed=reply.complete, stop=saved['stop'])))
"""


def default_reply(folder):
    call = subprocess.run(
        [dist.sys.executable, "-B", "-c", DEFAULT, DEFAULT_QUESTION, str(folder)],
        env=dist.environment(),
        cwd=dist.BOX,
        stdout=subprocess.PIPE,
        check=True,
        timeout=230,
    )
    answer = json.loads(call.stdout.splitlines()[-1])
    details = c.read(folder / "reply.json")
    for name, key in details["files"].items():
        c.check(folder / name, key)
    if (answer["output"], answer["stop"]) != (details["text"], details["stop"]):
        raise ValueError("The saved reply differs from the answer")
    return dict(
        input=DEFAULT_QUESTION,
        **answer,
        files=details["files"],
        reply=c.sha(folder / "reply.json"),
    )


def remove_private_lock(box):
    """A first GPU call creates a lock in an isolated checkout without ILM."""
    path = box / ".local/multimodal/ilm_gpu0.lock"
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_size
        or info.st_nlink != 1
        or not path.resolve().is_relative_to(box.resolve())
    ):
        raise ValueError("Unexpected GPU lock")
    with path.open("rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if stream.read(1) or path.stat().st_ino != info.st_ino:
            raise ValueError("Changed GPU lock")
        path.unlink()
    return {"path": str(path.relative_to(box)), "empty": True, "released": True}


def validate(pin, policy):
    from research.follow_ink.study import start
    from .verify import CASES, LIMIT, same

    tick = start("reader-access-standalone", budget=20)
    c.check(RULE, policy)
    source = E / "page.json"
    prior = c.read(source, pin)
    if prior["model"] != "page" or prior["acceleration"] != "replay":
        raise ValueError("Use the measured reader")
    final = E / "standalone.json"
    if final.exists():
        raise FileExistsError(final)
    commit = dist.git("rev-parse", "HEAD").decode().strip()
    bound = c.pins(
        [Path("research/reader_access") / p for p in ("verify.py", "distribute.py")]
        + [SELECT, RULE, source, "research/public_reader/assemble.py"]
    )
    W.mkdir(parents=True, exist_ok=True)
    from research.vision_paths import gpu_lock

    with TemporaryDirectory(dir=W) as tmp, gpu_lock().open("a+") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dest = Path(tmp).resolve()
        names, counts = clean(commit, dest / "checkout")
        results = {}
        installed = dist.command(
            "equisymbol.setup_reader", "--folder", str(dist.BUNDLE.resolve())
        )
        if installed != dist.command("equisymbol.setup_reader", "--check"):
            raise ValueError("Offline installation check differs")
        assets = browser()
        dist.verify(names)

        for i in (0, 2):
            page, q, _ = CASES[i]
            tag = f"{i}-typed"
            out = dest / tag
            now = perf_counter()
            stdout = dist.command(
                "equisymbol.reading",
                "--model",
                "page",
                "--device",
                "0",
                "--replay",
                "--page-text",
                page,
                "--text",
                q,
                "--limit",
                str(LIMIT),
                "--out",
                str(out),
            )
            seconds = perf_counter() - now
            orig = W / "page" / tag
            c.check(orig / "reply.json", prior["samples"][f"{tag}/reply.json"])
            parent = c.read(orig / "reply.json")
            reply = c.read(out / "reply.json")
            same(parent, reply)
            for file, sha in reply["files"].items():
                c.check(out / file, sha)
            fields = (
                "answer.eqg",
                "answer.png",
                "page.png",
                "decisions.eqg",
                "attention.f32",
                "question/glyphs.eqg",
            )
            for f in fields:
                c.check(out / f, prior["samples"][tag + "/" + f])
            if (
                stdout["text"] != reply["text"]
                or stdout["stop"] != reply["stop"]
                or reply["attention"] != parent["attention"]
            ):
                raise ValueError("The standalone answer changed")
            results[tag] = dict(
                files={f: reply["files"][f] for f in fields}, elapsed=seconds
            )
        lock = remove_private_lock(dist.BOX)
        default = default_reply(dest / "cpu")
        dist.verify(names)
        import shutil

        target = E / "cpu"
        if target.exists():
            raise FileExistsError(target)
        shutil.copytree(dest / "cpu", target)
    c.verify(bound)
    c.save(
        final,
        dict(
            commit=commit,
            bindings=bound,
            files=names,
            logical_bytes=counts,
            server=assets,
            installed=installed,
            checks=results,
            temporary_lock=lock,
            default=default,
            cost=c.cost(tick),
        ),
    )
    print(c.sha(final))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "verify"))
    parser.add_argument("pin", nargs="?")
    parser.add_argument("policy", nargs="?")
    args = parser.parse_args()
    if args.action == "select":
        print(choose("HEAD"), end="")
    else:
        validate(args.pin, args.policy)
