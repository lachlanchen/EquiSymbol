"""Assemble one offline edition from local assets on this workstation."""

from __future__ import annotations

import argparse
import ast
from importlib import metadata, util
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from . import start

ROOT = Path(__file__).resolve().parents[2]
C = Path("research/reader_kit")
E = Path("evidence/stream-v1")
W = Path(".local/stream-v1")
APP = Path("equisymbol/visual_dialogue")
COMBINED = E / "visual-dialogue/reader.json"
BASE_META = Path("evidence/multimodal/assets.json")
FONTS = Path("/usr/share/fonts")
SPEC = "26b0e9ebb0e48b16b1ed7b4af8ef9d552636b49a730eb5729aecc479d0256bc2"
PACKAGES = (
    "torch",
    "transformers",
    "tokenizers",
    "safetensors",
    "numpy",
    "Pillow",
    "fonttools",
    "regex",
    "torchvision",
    "tiktoken",
    "cffi",
    "triton",
    "scipy",
    "opencv-python-headless",
)
MOUNT = E / "book-plates/mount.json"
RESEARCH = {"research.vision_paths", "research.stream_runtime"}


def sources():
    """Follow local package and nested imports, including optional camera paths."""
    todo = set()
    read = set()

    def enqueue(name):
        parts = name.split(".")
        if parts[0] not in {"research", "radial", "equisymbol"}:
            return
        for n in range(1, len(parts) + 1):
            key = ".".join(parts[:n])
            if key not in read:
                todo.add(key)

    def tree(path, package):
        for x in ast.walk(ast.parse((ROOT / path).read_bytes(), filename=str(path))):
            if isinstance(x, ast.Import):
                for alias in x.names:
                    enqueue(alias.name)
            elif isinstance(x, ast.ImportFrom):
                base = util.resolve_name("." * x.level + (x.module or ""), package)
                enqueue(base)
                for alias in x.names:
                    enqueue(base + "." + alias.name)

    tree(C / "start.py", "")
    while todo:
        key = min(todo)
        todo.remove(key)
        read.add(key)
        name = Path(*key.split("."))
        file = name / "__init__.py"
        package = key
        if not (ROOT / file).is_file():
            file = name.with_suffix(".py")
            package = key.rpartition(".")[0]
        if not (ROOT / file).is_file():
            continue
        if key.startswith("research.") and key not in RESEARCH:
            raise ValueError(f"Unexpected program imported by reader: {key}")
        tree(file, package)
        yield file


class Contents:
    def __init__(self, dir):
        self.dir = dir
        self.files = {}

    def add(self, asset, group, expected=None, *, target=None, link=False):
        src = start.relative(ROOT, str(asset))
        rel = Path(target or asset)
        path = self.dir / rel
        if rel.is_absolute() or ".." in rel.parts or str(rel) in self.files:
            raise ValueError("Overlapping installation paths")
        path.parent.mkdir(parents=True, exist_ok=True)
        if link:
            os.link(src, path)
        else:
            shutil.copyfile(src, path)
        pin = start.digest(path)
        if expected is not None and expected != pin:
            raise ValueError(f"Change to mounted file {asset}")
        self.files[str(rel)] = {
            "group": group,
            "bytes": path.stat().st_size,
            "sha256": pin,
        }
        return path

    def read(self, asset, pin, group="records"):
        return json.loads(self.add(asset, group, pin).read_bytes())


def pins():
    from equisymbol.visual_dialogue import ink, layout, volume
    from radial import stream_visual_slots
    from radial.ilm import tokens
    from equisymbol import scan_alphabet

    return dict(
        fonts={str(FONTS / name): start.digest(FONTS / name) for name, _ in ink.FACES},
        base=stream_visual_slots.PIN,
        revision=stream_visual_slots.REV,
        layout=layout.CHECKSUM,
        catalogue=volume.DIGEST,
        mount=scan_alphabet.EXPECTED,
        tiles=tokens.TILES,
        alphabet=tokens.NATIVE,
    )


def foundation(build, rules, bindings):
    build.add(C / "start.py", "launch", target="__main__.py")
    for f in sources():
        build.add(f, "source", bindings.get(str(f)))
    # A package marker avoids accidental imports from a local 'research' package.
    build.add(C / "__init__.py", "source", target="research/__init__.py")
    for f in ("index.html", "app.js", "style.css"):
        name = APP / "studio" / f
        build.add(name, "browser", bindings.get(str(name)))
    for name in ("calendar", "train", "parcel", "umbrella"):
        for item, ext in (("question", "jpg"), ("page", "png")):
            for n in range(2):
                build.add(
                    Path("equisymbol/sight_ui/examples") / f"{name}-{item}-{n}.{ext}",
                    "samples",
                )
    for f, pin in (
        ("bytes.json", rules["alphabet"]),
        ("tiles/manifest.json", rules["tiles"]),
        ("tiles/palette.bin", None),
        ("tiles/fonts-hanazono.LICENSE.txt", None),
        ("tiles/fonts-noto-cjk.LICENSE.txt", None),
    ):
        build.add(Path("models/glyph-stream") / f, "alphabet", pin, link=True)
    build.add(
        W / "document-reading/locate.safetensors",
        "detector",
        rules["layout"],
        link=True,
    )
    spec = build.read(BASE_META, rules["base"])["base"]
    if spec["revision"] != rules["revision"]:
        raise ValueError("Different visual backbone")
    for item in spec["files"]:
        name = item["file"]
        if Path(name).name != name:
            raise ValueError("Expected local base filename")
        build.add(
            Path(".local/multimodal/base") / name,
            "backbone" if name == "model.safetensors" else "processor",
            item["sha256"],
            link=True,
        )


def weight(build, path, receipt, expected, group):
    meta = build.read(E / receipt, None)
    if not expected or meta["weights"] != expected:
        raise ValueError(f"Unexpected edition at {receipt}")
    build.add(W / path, group, expected, link=True)


def books(build, rules, edition):
    weight(
        build,
        "visual-library/book.safetensors",
        "visual-library/fit.json",
        edition.book_weights,
        "reference",
    )
    law = "inline-glyphs/" + edition.mixed
    weight(build, law + ".safetensors", law + ".json", edition.mixed_weights, "inline")
    cat = build.read(E / "shelf/fit.json", rules["catalogue"])
    build.add(W / "shelf/fit.db", "dictionary", cat["index"], link=True)
    build.add(W / "heritage/fit.bits", "dictionary", cat["tiles"], link=True)
    local = W / "visual-library/characters"
    other = build.read(local / "edition.json", edition.characters)
    for key, name in (("index", "catalogue.db"), ("tiles", "pictures.bits")):
        build.add(local / name, "characters", other[key], link=True)
    mount = build.read(MOUNT, rules["mount"])
    for name in ("route", "sensor", "detector"):
        item = mount["assets"][name]
        build.add(item["file"], "camera", item["sha256"], link=True)


def read_local(path, pin):
    f = start.relative(ROOT, str(path))
    if not pin or start.digest(f) != pin:
        raise ValueError(f"Different release at {path}")
    return json.loads(f.read_bytes())


def variants(build, release, choice, history):
    options = dict(books=True, choice=None, history=None)
    if choice:
        doc = read_local(E / "answer-choice/result.json", choice)
        head = read_local(E / "answer-choice/fit.json", doc["trained"])
        build.add(
            W / "answer-choice/head.safetensors", "choice", head["weights"], link=True
        )
        options["choice"] = dict(
            release=choice,
            base=head["model"]["base"],
            weights=head["weights"],
            eligible=doc["eligible"] is True,
        )
    if history:
        from dataclasses import asdict
        from equisymbol.history_reader import Edition

        visit = read_local(E / "script-history/browser.json", history)
        if visit["combined"] != release or (
            choice and visit["choice"] != head["weights"]
        ):
            raise ValueError("Different shared reader")
        update = Edition.read(visit["result"], visit["trained"])
        build.add(
            W / "script-history/remove.safetensors",
            "history",
            update.weights,
            link=True,
        )
        options["history"] = dict(
            release=history,
            edition=asdict(update),
            qualified={
                k: visit["recommendation"][k] is True for k in ("auto", "explicit")
            },
        )
    return options


def shared_lock(folder):
    from research.vision_paths import gpu_lock

    source = gpu_lock()
    for gpu in (0, 1):
        path = source.with_name(f"ilm_gpu{gpu}.lock")
        with path.open("a+"):
            pass
        if path.is_symlink() or path.stat().st_size:
            raise ValueError("Expected empty device lock")
        os.link(path, folder / ".local/multimodal" / path.name)


def install(dest, release, *, library=False, choice=None, history=None):
    from equisymbol.visual_reader import Edition

    if (choice or history) and not library:
        raise ValueError(
            "Automatic selection and history require the illustrated edition"
        )
    dest = Path(dest).resolve()
    if (
        dest.is_relative_to(ROOT) and not dest.is_relative_to(ROOT / W / "reader-kit")
    ) or dest.exists():
        raise ValueError(
            "Use a new private directory outside the source or in .local/stream-v1/reader-kit"
        )
    if not release or start.digest(ROOT / COMBINED) != release:
        raise ValueError("Wrong release pin")
    if start.digest(ROOT / E / "reader-kit/protocol.md") != SPEC:
        raise ValueError("Unexpected deployment specification")
    edition = Edition.checked(ROOT / COMBINED)
    rules = pins()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "private"
        folder.mkdir(mode=0o700)
        build = Contents(folder)
        meta = read_local(COMBINED, release)
        options = dict(books=False, choice=None, history=None)
        foundation(build, rules, meta["bindings"])
        if edition.writer != "untouched":
            key = "visual-dialogue/" + edition.writer
            weight(
                build,
                key + ".safetensors",
                key + ".json",
                edition.writing_weights,
                "writing",
            )
        if library:
            books(build, rules, edition)
            options = variants(build, release, choice, history)
        shared_lock(folder)
        record = dict(
            format=start.FORMAT,
            plan=SPEC,
            reader=release,
            edition=meta["edition"],
            options=options,
            packages={k: metadata.version(k) for k in PACKAGES},
            fonts=rules["fonts"],
            opencv=start.opencv(),
            files=build.files,
            bytes=start.amounts(build.files),
        )
        file = folder / "inventory.json"
        file.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
        pin = start.digest(file)
        if start.verify(folder, pin) != record:
            raise ValueError("Installed file inventory differs")
        folder.rename(dest)
    return pin, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--reader", required=True, help="SHA-256 of the measured combined reader"
    )
    parser.add_argument("--books", action="store_true")
    parser.add_argument("--choice", help="SHA-256 of the question selection result")
    parser.add_argument("--history", help="SHA-256 of the history browser check")
    options = parser.parse_args()
    pin, rec = install(
        options.out,
        options.reader,
        library=options.books,
        choice=options.choice,
        history=options.history,
    )
    print(json.dumps(dict(pin=pin, files=len(rec["files"]), bytes=rec["bytes"])))


if __name__ == "__main__":
    main()
