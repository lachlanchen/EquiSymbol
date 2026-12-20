"""Install a file allowlist from a public Git tree in isolation. No corpus, no calls."""

from __future__ import annotations
import ast
from collections import Counter
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

E = Path("evidence/stream-v1/public-reader")
W = Path(".local/stream-v1/public-reader")
C = Path("research/public_reader")
BOX = W / "public"
PUBLIC = "09e7bdaf18b33a31a1245b885a11473c97b025da"
BUNDLE = Path(".local/multimodal/base")
RECORD = E / "installation.json"
G = "models/glyph-stream/"
STATIC = (
    "evidence/multimodal/assets.json",
    "evidence/stream-v1/assistant/model.json",
    *[
        G + name
        for name in (
            "bytes.json",
            "tiles/manifest.json",
            "tiles/palette.bin",
            "tiles/fonts-hanazono.LICENSE.txt",
            "tiles/fonts-noto-cjk.LICENSE.txt",
            "vision.json",
            "alphabet.json",
            "line.safetensors",
            "compass.safetensors",
            "layout.safetensors",
            "flow/letter-prior.int8",
            "flow/small-print.safetensors",
        )
    ],
)


def git(*args):
    return subprocess.check_output(["git", *args])


def entries():
    """Use regular files from the selected tree only."""
    rows = git(
        "ls-tree",
        "-rz",
        PUBLIC,
        "--",
        "equisymbol",
        "radial",
        "research/stream_runtime.py",
        "research/vision_paths.py",
        *STATIC,
    )
    result = {}
    for line in rows.split(b"\0"):
        if line:
            header, path = line.decode().split("\t", 1)
            mode, kind, oid = header.split()
            if kind == "blob" and mode in ("100644", "100755"):
                result[path] = oid
    return result


def files(tree):
    names = {"equisymbol.reading", "equisymbol.setup_reader"}
    done = set()
    out = set()

    def enqueue(mod):
        parts = mod.split(".")
        if parts[0] in {"equisymbol", "research", "radial"}:
            for i in range(1, len(parts) + 1):
                name = ".".join(parts[:i])
                if name not in done:
                    names.add(name)

    while names:
        mod = names.pop()
        done.add(mod)
        enqueue(mod)
        path = mod.replace(".", "/")
        pkg = mod
        key = path + "/__init__.py"
        if key not in tree:
            key = path + ".py"
            pkg = mod.rpartition(".")[0]
        if key not in tree or key in out:
            continue
        out.add(key)
        nodes = ast.parse(git("cat-file", "blob", tree[key]))
        for node in ast.walk(nodes):
            if isinstance(node, ast.Import):
                for a in node.names:
                    enqueue(a.name)
            elif isinstance(node, ast.ImportFrom):
                base = importlib.util.resolve_name(
                    "." * node.level + (node.module or ""), pkg
                )
                enqueue(base)
                for a in node.names:
                    enqueue(base + "." + a.name)
    roots = (
        "equisymbol/reading_ui/",
        "equisymbol/interleaved_ui/",
        "equisymbol/sight_ui/examples/",
    )
    for key in tree:
        if key.startswith(roots) and key.endswith(
            (".html", ".css", ".js", ".jpg", ".png")
        ):
            out.add(key)
    return sorted(out.union(STATIC))


def environment():
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", "PYTHONHOME", "EQUISYMBOL_ILM_ROOT")
    }
    return dict(
        env,
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HOME=str((W / "cache").resolve()),
        PYTHONDONTWRITEBYTECODE="1",
    )


def line(*args):
    return [sys.executable, "-B", "-u", "-m", *args]


def command(*args):
    process = subprocess.run(
        line(*args),
        cwd=BOX,
        env=environment(),
        check=True,
        stdout=subprocess.PIPE,
        timeout=300,
    )
    return json.loads(process.stdout.splitlines()[-1])


def extract():
    tree = entries()
    include = files(tree)
    BOX.mkdir(parents=True, exist_ok=False)
    codes = {}
    totals = Counter()
    for key in include:
        dest = BOX / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        if key.startswith(G):
            # Immutable, tracked optical weights need no second copy here.
            if git("hash-object", key).strip().decode() != tree[key]:
                raise ValueError("Different model asset " + key)
            os.link(key, dest)
        else:
            dest.write_bytes(git("cat-file", "blob", tree[key]))
        data = dest.read_bytes()
        codes[key] = sha256(data).hexdigest()
        totals[key.split("/", 1)[0]] += len(data)
    return codes, dict(totals)


def verify(files):
    for key, pin in files.items():
        if sha256((BOX / key).read_bytes()).hexdigest() != pin:
            raise ValueError(key)
    allowed = set(files)
    base_files = json.loads((BOX / STATIC[0]).read_bytes())["base"]["files"]
    for row in base_files:
        f = BOX / BUNDLE / row["file"]
        if not f.is_symlink() or not f.samefile(BUNDLE / f.name):
            raise ValueError("Should refer to the original shared file")
        allowed.add(str(f.relative_to(BOX)))
    content = {str(f.relative_to(BOX)) for f in BOX.rglob("*") if f.is_file()}
    if content != allowed:
        raise ValueError(sorted(content ^ allowed))


def run(spec):
    from research.visual_dialogue import common as c

    start = c.start()
    rule = E / "protocol.md"
    c.check(rule, spec)
    if RECORD.exists():
        raise FileExistsError(RECORD)
    files, totals = extract()
    check = command("equisymbol.setup_reader", "--folder", str(BUNDLE.resolve()))
    verify(files)
    c.save(
        RECORD,
        dict(
            commit=PUBLIC,
            files=files,
            logical_bytes=totals,
            checked=check,
            bindings=c.pins([C / "assemble.py", rule]),
            cost=c.cost(start),
        ),
    )
    print("Public directory", len(files), totals, check)


if __name__ == "__main__":
    run(sys.argv[1])
