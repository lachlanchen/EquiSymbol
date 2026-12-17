"""A complete, offline EquiSymbol reader. Run python /path/to/reader help."""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


INDEX = "inventory.json"


def digest(p):
    h = sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(root, expected=None):
    """Detect installation errors. An external digest identifies the intended installation."""
    p = root / INDEX
    pin = digest(p)
    if expected is not None and pin != expected:
        raise ValueError("Wrong release fingerprint")
    cfg = json.loads(p.read_bytes())
    members = cfg["members"]
    if cfg.get("edition") != 1 or len(members) == 0 or cfg["model"] not in members:
        raise ValueError("Incomplete inventory")
    checked = set()
    for f in root.rglob("*"):
        k = f.relative_to(root).as_posix()
        if f.is_symlink():
            raise ValueError(f"Unexpected symbolic link {k}")
        if f.is_dir() or k == INDEX:
            continue
        # CPython may cache the directory's entry point before executing main().
        # Imported application modules always run with bytecode writes disabled.
        if f.parent == root / "__pycache__" and f.match("__main__.*.pyc"):
            continue
        if k not in members:
            raise ValueError(
                f"Unexpected file {k}. Save user input and output outside the reader folder."
            )
        if f.stat().st_size != members[k]["bytes"] or digest(f) != members[k]["sha256"]:
            raise ValueError(f"Changed file {k}")
        checked.add(k)
    if checked != set(members):
        raise ValueError("Missing files: " + ", ".join(sorted(set(members) - checked)))
    return cfg, pin


def reader(root, cfg, device):
    import torch
    from equisymbol.visual_workspace import Workspace
    from equisymbol import __file__ as code
    from radial import __file__ as core

    for imported in (code, core):
        Path(imported).resolve().relative_to(root)
    torch.set_num_threads(1)
    kind = cfg["format"]
    if kind == "equisymbol.page.v1":
        from equisymbol.whole_page import Reader as Model
    elif kind == "one-field/1":
        from equisymbol.field_system import OneField as Model
    elif kind == "equisymbol.phrase.v1":
        if cfg["arm"] in ("bound", "permuted"):
            from equisymbol.phrase_system import System as Model
        else:
            from equisymbol.geometry_system import System as Model
    else:
        raise ValueError("Unsupported visual reader")
    k = cfg["model"]
    pin = cfg["members"][k]["sha256"]
    model = Model.load(root / k, pin, device=device)
    return Workspace(model, pin, kind=kind)


def absolute(parts, where):
    def link(kind, item):
        if kind in ("text", "tokens"):
            return item
        if kind == "frames":
            files = json.loads(item)
            if not isinstance(files, list) or not all(isinstance(v, str) for v in files):
                raise ValueError("Supply frame paths in a JSON list")
            return json.dumps([str(where / v) for v in files])
        return str(where / item)

    return [(k, link(k, text)) for k, text in parts or []]


def cli(root, cfg, args, where):
    from equisymbol import field

    parser = field.parser()
    parser.description = "Read, quote and draw using the installed visual model."
    for flag in parser._actions:
        if flag.dest in ("manifest", "sha256"):
            flag.default = None
            flag.required = False
            flag.help = argparse.SUPPRESS
        if flag.dest == "action" and cfg["format"] != "one-field/1":
            flag.choices = ("read", "open", "write")
        if flag.dest == "sites" and cfg["format"] != "one-field/1":
            flag.help = argparse.SUPPRESS
    a = parser.parse_args(args)
    if a.manifest is not None or a.sha256 is not None:
        raise ValueError("This installation has a single model")
    a.output = where / a.output
    if a.output.resolve().is_relative_to(root):
        raise ValueError("Save output outside this installation")
    a.source = absolute(a.source, where)
    a.question = absolute(a.question, where)
    a.edit = [
        k.partition("=@")[0] + "=@" + str(where / k.partition("=@")[2]) if "=@" in k else k
        for k in a.edit
    ]
    field.validate(a)
    session = reader(root, cfg, a.device)
    a.sha256 = session.info["digest"]
    if a.action == "fill" and not session.info["can_fill"]:
        raise ValueError("No fill head in this model")
    result = field.execute(a, session.model)
    print(
        json.dumps(
            dict(
                result=str(a.output / "result.json"),
                model=a.sha256,
                length=result["length"],
                camera=result["camera"],
                answers=[
                    dict(
                        text=x.get("spelling", {}).get("text"),
                        stop=x.get("stop"),
                        frames=x.get("answer", {}).get("frames", []),
                    )
                    for x in result["answers"]
                ],
            ),
            ensure_ascii=False,
        )
    )


def serve(root, cfg, args):
    from equisymbol.lightbox import Local

    p = argparse.ArgumentParser(description="Open one private workspace in a browser on this computer.")
    p.add_argument(
        "--port", type=int, default=0, help="Choose an available port automatically by default"
    )
    p.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    o = p.parse_args(args)
    session = reader(root, cfg, o.device)
    with Local(session, o.port, examples=root / "examples") as service:
        print(json.dumps(session.info), flush=True)
        print(service.url + "/?sample=empty", flush=True)
        try:
            service.serve_forever()
        except KeyboardInterrupt:
            pass


def main(args=None):
    if not __debug__:
        raise RuntimeError("Keep checks enabled")
    sys.dont_write_bytecode = True
    root = Path(__file__).resolve().parent
    where = Path.cwd()
    args = list(sys.argv[1:] if args is None else args)
    if not args or args[0] in ("-h", "--help", "help"):
        print("Use python READER serve, check [INVENTORY_SHA256], open, read or write.")
        print(
            "Example: python READER read --source-image note.png --question 'What day?' --output answer"
        )
        print(
            "Use read --help for glyph, symbol and image options. The browser starts in memory with serve."
        )
        return
    check = args[0] == "check"
    if check and len(args) > 2:
        raise ValueError("Expected at most one external fingerprint")
    cfg, fingerprint = verify(root, args[1] if check and len(args) == 2 else None)
    if check:
        print(
            json.dumps(
                {k: v for k, v in cfg.items() if k != "members"}
                | dict(sha256=fingerprint, files=len(cfg["members"]))
            )
        )
        return
    if args[0] not in ("read", "open", "write", "fill", "serve"):
        raise ValueError("Choose a command. Run with help to list commands.")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    if not any(k in ("cuda", "cuda:0", "--device=cuda", "--device=cuda:0") for k in args):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.chdir(root)
    try:
        if args[0] == "serve":
            serve(root, cfg, args[1:])
        else:
            cli(root, cfg, args, where)
    finally:
        os.chdir(where)


if __name__ == "__main__":
    main()
