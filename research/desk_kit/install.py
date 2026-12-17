"""Add an interactive desk and optional illustrated catalogue to a local reading kit.

Use private storage. No index or fitted state is uploaded. Large immutable model
assets are linked to previously verified files unless --copy is requested.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from research.reading_kit import export as e, start

ROOT = e.ROOT
FOLDER = Path("evidence/stream-v1")
CARD = FOLDER / "assistant/model.json"
CARD_SHA = "e9a54e35e12f22ba3a0f013723ceebbde2fe7056f86559a15031a203b50de608"
TITLE = FOLDER / "visual-subjects/subject.safetensors"
TITLE_SHA = "b9e3ad786e85176a8306b972d642bc262b43e117be3ac3aca4a8d3e1495b7486"
# No research modules, exam data, private responses or external language models.
DESK = (
    "book_composer",
    "book_study",
    "desk_files",
    "extended_reading",
    "glyph_composition",
    "learned_query",
    "measured_ink",
    "overlap_law",
    "point_page",
    "strip_memory",
    "strip_writer",
    "study",
    "visible_reply",
    "visible_spans",
    "visual_subjects",
)
EXTRA = (
    "write_glyphs",
    "stream_foreign_words",
    "stream_interleaved",
    "stream_mix_decode",
    "stream_illustrate",
    "stream_mixed_writer",
    "stream_illustrated_writer",
    "stream_dialogue_binding",
    "stream_reading_room",
)


def copy_to(src, dest, table, name, category, pin=None, link=False):
    rel = Path(name)
    source = ROOT / src
    if rel.is_absolute() or ".." in rel.parts or rel.as_posix() in table:
        raise ValueError("Duplicate or external asset")
    if source.resolve(strict=True) != source or not source.is_relative_to(ROOT) or not source.is_file():
        raise ValueError("Use a regular project file")
    check = start.digest(source)
    if pin is not None and check != pin:
        raise ValueError("Incorrect input digest at " + str(name))
    where = dest / rel
    where.parent.mkdir(exist_ok=True, parents=True)
    if where.exists() or where.is_symlink():
        raise FileExistsError(where)
    if link:
        os.link(source, where)
    else:
        shutil.copyfile(source, where)
    table[rel.as_posix()] = dict(group=category, sha256=check, bytes=source.stat().st_size)
    return rel


def mode(cfg, cpu, long):
    if cfg["format"] == "equisymbol.page.v1":
        kind = "page"
    elif cfg["format"] == "equisymbol.phrase.v1":
        kind = "phrase" if cfg["arm"] in ("bound", "permuted") else "evidence"
    else:
        raise ValueError("Choose a page or phrase model")
    if (cpu or long) and (kind != "phrase" or cfg["arm"] != "bound"):
        raise ValueError("The CPU and long-page proofs refer to the Bound reader only")
    return kind


def augment(dest, model, pin, *, cpu=None, long=None, writer=None, catalogue=False, copy=False):
    e.stage(dest, Path(model), pin, copy=copy)
    cfg, _ = start.verify(dest)
    kind = mode(cfg, cpu, long)
    files = cfg["members"]
    files["installation.py"] = files.pop("__main__.py")
    (dest / "__main__.py").rename(dest / "installation.py")

    def include(f, category="python", *, expected=None, local=None, large=False):
        return copy_to(f, dest, files, local or f, category, expected, large and not copy)

    for folder, items in [("equisymbol", DESK), ("radial", EXTRA)]:
        for item in items:
            f = Path(folder) / (item + ".py")
            if str(f) not in files:
                include(f)
    for name in ("index.html", "study.js", "study.css"):
        include(Path("equisymbol/study_ui") / name, "browser")
    for example in ("mark.png", "print.png"):
        include(e.DEMO / example, "example")
    include(Path(__file__).relative_to(ROOT).with_name("launch.py"), local="__main__.py")
    include(TITLE, "model", expected=TITLE_SHA, large=True)
    include(CARD, "manifest", expected=CARD_SHA)
    desk = dict(kind=kind, cpu=cpu, long=long, catalogue=bool(catalogue), writer=None)
    if catalogue:
        library = json.loads((ROOT / CARD).read_bytes())["library"]
        if library["partition"] != "fit":
            raise ValueError("Only the ordinary training catalogue is allowed")
        for field, token in [("file", "index"), ("pictures", "tiles")]:
            include(Path(library[field]), "catalogue", expected=library[token], large=True)

    def approval(relative, digest):
        rel = include(FOLDER / relative, "decision", expected=digest)
        return json.loads((dest / rel).read_bytes())

    if cpu:
        report = approval("visual-phrases/cpu/result.json", cpu)
        if report["bindings"]["model"] != pin or not report["summary"]["passed"]:
            raise ValueError("Unapproved CPU path")
    if long:
        verdict = approval("overlap-reading/result.json", long)
        test = approval("overlap-reading/freeze.json", verdict["bindings"]["freeze"])
        if test["bindings"]["model"] != pin or verdict["decision"]["use"] not in ("raw", "overlap"):
            raise ValueError("Unapproved long page path")
        desk["method"] = verdict["decision"]["use"]
    if writer:
        spec, hash_value = writer
        source = Path(spec).absolute().relative_to(ROOT)
        if ".." in source.parts or source.suffix != ".json" or not hash_value:
            raise ValueError("Use the canonical writer manifest and SHA-256")
        include(source, "manifest", expected=hash_value)
        manifest = json.loads((dest / source).read_bytes())
        if (
            manifest["format"] != "equisymbol.strips.v1"
            or manifest["titles"] != TITLE_SHA
            or manifest["execution"] not in ("ordinary", "incremental")
            or set(manifest["files"]) != {"weights", "literals"}
        ):
            raise ValueError("Unsupported writer card")
        for item in manifest["files"].values():
            f = Path(os.path.normpath(source.parent / item["path"]))
            if f.is_absolute() or ".." in f.parts:
                raise ValueError("Writer path out of scope")
            include(f, "model", expected=item["sha256"], large=True)
        desk["writer"] = [str(source), hash_value]
    tally = Counter()
    for item in files.values():
        tally[item["group"]] += item["bytes"]
    cfg.update(bytes=dict(tally), desk=desk)
    inventory = dest / start.INDEX
    inventory.write_text(json.dumps(cfg, sort_keys=True, ensure_ascii=True, indent=1) + "\n")
    check, key = start.verify(dest)
    if check != cfg:
        raise ValueError("Incorrect installation")
    return {k: v for k, v in cfg.items() if k != "members"} | dict(
        sha256=key, files=len(files), total_bytes=sum(tally.values()) + inventory.stat().st_size
    )


def install(out, model, pin, **extra):
    root = Path(out).absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError("Keep the existing installation")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as folder:
        stage = Path(folder) / "desk"
        stage.mkdir(mode=0o700)
        info = augment(stage, model, pin, **extra)
        stage.rename(root)
    return info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--cpu-proof", dest="cpu")
    p.add_argument("--long-proof", dest="long")
    p.add_argument("--composition", nargs=2, dest="writer", metavar=("MANIFEST", "SHA256"))
    p.add_argument(
        "--catalogue", action="store_true", help="Include the local training edition for private use"
    )
    p.add_argument(
        "--copy", action="store_true", help="Write an independent installation on a second device"
    )
    options = vars(p.parse_args(argv))
    options["model"] = options.pop("manifest")
    options["pin"] = options.pop("sha256")
    print(json.dumps(install(**options), indent=2))


if __name__ == "__main__":
    main()
