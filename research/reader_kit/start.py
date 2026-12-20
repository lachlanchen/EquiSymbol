"""Check or open one private visual reader. The installation includes no cached answers."""

import argparse
from collections import Counter
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import sys


FORMAT = "equisymbol.local.visual.1"
ROOT = Path(__file__).resolve().parent


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for b in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(b)
    return checksum.hexdigest()


def relative(root, name):
    p = root / name
    if (
        Path(name).is_absolute()
        or ".." in Path(name).parts
        or p.resolve(strict=True) != p
        or not p.is_file()
    ):
        raise ValueError("Need an ordinary file within the installation")
    return p


def amounts(files):
    total = Counter()
    for entry in files.values():
        total[entry["group"]] += entry["bytes"]
    return dict(total)


def opencv():
    import cv2

    path = Path(cv2.__file__).parent
    libs = sorted(path.glob("cv2*.so"))
    if len(libs) != 1:
        raise ValueError("Expected one active OpenCV library")
    return dict(version=cv2.__version__, filename=libs[0].name, digest=digest(libs[0]))


def verify(home, pin=None):
    target = relative(home, "inventory.json")
    if pin and pin != digest(target):
        raise ValueError("Unexpected installation digest")
    record = json.loads(target.read_bytes())
    if record["format"] != FORMAT or amounts(record["files"]) != record["bytes"]:
        raise ValueError("Unknown installation")
    for name, fields in record["files"].items():
        p = relative(home, name)
        if p.stat().st_size != fields["bytes"] or digest(p) != fields["sha256"]:
            raise ValueError(f"File changed in visual reader: {name}")
    permitted = set(record["files"]) | {
        "inventory.json",
        ".local/multimodal/ilm_gpu0.lock",
        ".local/multimodal/ilm_gpu1.lock",
    }
    if any(
        p.is_symlink() or (not p.is_dir() and str(p.relative_to(home)) not in permitted)
        for p in home.rglob("*")
    ):
        raise ValueError("Unexpected file in installation")
    if "opencv" in record and record["opencv"] != opencv():
        raise ValueError("Different OpenCV library")
    for path, expected in record["fonts"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Missing or different font: {path}")
    for package, v in record["packages"].items():
        if importlib.metadata.version(package) != v:
            raise ValueError(f"Use the tested version of {package} ({v})")
    return record


def options(args, edition, caller):
    from equisymbol.visual_dialogue import __main__ as cli

    opt = cli.parser().parse_args(["--model", edition["writer"], *args])
    if (
        opt.model != edition["writer"]
        or opt.pointer
        or opt.expected not in (None, edition["writing_weights"])
    ):
        raise ValueError("Use the installed writer")
    opt.expected = edition["writing_weights"]
    for key, val in vars(opt).items():
        if (
            key.startswith(("page_", "question_"))
            and not key.endswith("_text")
            and val is not None
        ):
            setattr(opt, key, str(caller / val))

    def absolute(raw):
        number, sign, ref = raw.partition("=")
        if not sign or not ref:
            raise ValueError("Specify INDEX=IMAGE")
        return raw if ref == "-" else number + "=" + str(caller / ref)

    opt.replace = [absolute(a) for a in opt.replace]
    opt.out = (caller / opt.out).resolve()
    if opt.out == ROOT or opt.out.is_relative_to(ROOT):
        raise ValueError("Store your answers outside the installed reader")
    return opt


def lock(device):
    if device == "cpu":
        return
    from research.vision_paths import gpu_lock

    key = "ilm_gpu" + device + ".lock"
    if not gpu_lock().with_name(key).samefile(ROOT / ".local/multimodal" / key):
        raise ValueError("Device lock differs from the installed workstation")


def main():
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "--meter",
        action="store_true",
        help="Report allocated GPU memory after inference",
    )
    p.add_argument("--pin", help="Expected SHA-256 of inventory.json")
    commands = p.add_subparsers(dest="cmd", required=True)
    commands.add_parser("check", help="Verify installation and list measured files")
    web = commands.add_parser("serve", help="Start the private loopback browser")
    web.add_argument("--device", choices=("0", "1", "cpu"), default="cpu")
    web.add_argument("--port", type=int, default=8193)
    web.add_argument(
        "--automatic",
        action="store_true",
        help="Choose the answer alphabet from the pictured question",
    )
    commands.add_parser(
        "answer",
        add_help=False,
        help="Write from a page and question. See answer --help.",
    )
    args, rest = p.parse_known_args()
    if args.cmd != "answer" and rest:
        p.error("Unexpected arguments")
    work = Path.cwd()
    os.chdir(ROOT)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    record = verify(ROOT, args.pin)
    if args.cmd == "check":
        print(
            json.dumps(
                dict(
                    sha256=digest(ROOT / "inventory.json"),
                    edition=record["edition"],
                    options=record["options"],
                    files=len(record["files"]),
                    bytes=record["bytes"],
                    total=sum(record["bytes"].values()),
                ),
                indent=2,
            )
        )
        return
    if args.meter:
        import atexit

        def meter():
            import torch

            if torch.cuda.is_initialized():
                print(
                    "max_allocated",
                    torch.cuda.max_memory_allocated(),
                    file=sys.stderr,
                    flush=True,
                )

        atexit.register(meter)
    if args.cmd == "answer":
        opt = options(rest, record["edition"], work)
        lock(opt.device)
        from equisymbol.visual_dialogue import __main__ as cli

        cli.run(opt)
        return
    lock(args.device)
    if not 1024 <= args.port <= 65535:
        p.error("Choose a port from 1024 to 65535")
    if args.automatic and not record["options"]["choice"]:
        p.error("This edition lacks automatic selection")
    serve(record, args.device, args.port, automatic=args.automatic)


def serve(record, device, port, *, automatic=False):
    from equisymbol import visual_reader
    from equisymbol.visual_dialogue.web import Studio

    settings = record["options"]
    included = settings["books"]
    edition = visual_reader.Edition(**record["edition"])
    print(edition.describe(included), flush=True)
    with visual_reader.open_reader(device, books=included, edition=edition) as (
        model,
        reader,
    ):
        if settings["history"]:
            from equisymbol import history_reader

            history = history_reader.Edition(**settings["history"]["edition"])
            reader = history_reader.History(reader, history.restore(reader), history)
            ok = (
                history.research
                and settings["history"]["qualified"][
                    "auto" if automatic else "explicit"
                ]
            )
            print("History", "qualified" if ok else "experimental", flush=True)
        controller = None
        if automatic:
            from equisymbol.visual_dialogue.automatic import Reader
            from equisymbol.visual_dialogue.choice import Choice

            choice = settings["choice"]
            if choice["base"] != model.about["base"]:
                raise ValueError("Unexpected book model")
            controller = Reader(
                reader, Choice.load(choice["weights"]), recommended=choice["eligible"]
            )
            print(
                "Question selection",
                "qualified" if choice["eligible"] else "experimental",
                flush=True,
            )
        with Studio(port, model, library=reader, automatic=controller) as server:
            url = f"http://127.0.0.1:{server.server_port}/"
            print(url + "?sample=train&lang=zh", flush=True)
            if included:
                print(url + "?sample=water&lang=zh", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        importlib.metadata.PackageNotFoundError,
    ) as e:
        raise SystemExit(str(e))
