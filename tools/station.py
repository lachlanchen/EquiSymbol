"""Open an installed line reader. Run with python -IB station.py --help."""

import sys
import os
from pathlib import Path
import json
from hashlib import sha256
from argparse import ArgumentParser

ROOT = Path(__file__).resolve().parent
FORMAT = "EquiSymbol/Station/1"


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify(root=ROOT, expected=None):
    f = root / "inventory.json"
    if f.is_symlink() or (expected and digest(f) != expected):
        raise ValueError("Invalid reading station inventory")
    doc = json.loads(f.read_bytes())
    if doc.get("format") != FORMAT or "station.py" not in doc.get("files", {}):
        raise ValueError("Unknown reading station")
    files = doc["files"]
    names = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Unexpected file link")
        if path.is_dir() or path == f:
            continue
        name = path.relative_to(root).as_posix()
        info = files.get(name)
        if (
            not info
            or not path.is_file()
            or path.stat().st_size != info["bytes"]
            or digest(path) != info["sha256"]
        ):
            raise ValueError("Unexpected or changed file " + name)
        names.add(name)
    if names != set(files):
        raise ValueError("Missing station asset")
    return doc


def prepare(root=ROOT):
    if not sys.flags.isolated:
        raise ValueError("Use python -IB station.py")
    os.umask(0o077)
    sys.dont_write_bytecode = True
    os.environ.update(
        CUDA_VISIBLE_DEVICES="-1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    for name in ("EQUISYMBOL_ILM_ROOT", "WORLD_SIZE", "LOCAL_RANK", "PYTHONPATH"):
        os.environ.pop(name, None)
    sys.path.insert(0, str(root))


def main(argv=None):
    prepare()
    cli = ArgumentParser(
        description="Read a short English passage on one CPU. Use a private working directory outside this installation."
    )
    cli.add_argument("action", choices=("check", "ask", "serve", "client"))
    cli.add_argument("args", nargs="...")
    flags = cli.parse_args(argv)
    info = verify()
    if info["files"] and any(r["kind"] == "extension" for r in info["files"].values()):
        sys.path.insert(1, str(ROOT / "packages"))
    if flags.action == "client":
        import runpy

        sys.argv = [str(ROOT / "ilm_client.py"), *flags.args]
        return runpy.run_path(sys.argv[0], run_name="__main__")
    if flags.action == "ask":
        from equisymbol import follow_page

        if any(k.startswith("--net") for k in flags.args):
            cli.error("This station uses the line reader")
        return follow_page.main(["--network", "printed", *flags.args])
    if flags.action == "serve":
        p = ArgumentParser(description="Start the desktop reader on local loopback")
        p.add_argument("--port", type=int, default=8269)
        parsed = p.parse_args(flags.args)
        if not 1024 <= parsed.port <= 65535:
            p.error("Use a local unprivileged port")
        from equisymbol.document_eye import room

        sys.argv = [
            str(ROOT / "station.py"),
            "--cpu",
            "--study-only",
            "--port",
            str(parsed.port),
        ]
        return room.main()
    if flags.args:
        cli.error("Use check without extra arguments")
    from equisymbol.document_eye.standalone import standalone

    with standalone(True) as workspace:
        about = workspace.net.about
        if (
            about["network"] != "printed"
            or about["device"] != "cpu"
            or about["release"] != info["release"]
        ):
            raise RuntimeError("This folder opened the wrong reader")
        print(
            json.dumps(
                {
                    "about": about,
                    "size": info["size"],
                    "program_files": len(info["files"]),
                    "python": sys.version,
                    "index": digest(ROOT / "inventory.json"),
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit("Reading station could not start. " + str(exc)) from None
