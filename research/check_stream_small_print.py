"""Run the public head in clean directories containing only public assets.

Audit module imports and local file reads in the new process. No private
trainer, page model, network, or reference answer is required.
"""

from __future__ import annotations
import sys
import json
import os
import shutil
import subprocess
from time import perf_counter
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory

from radial import stream_small_print as small
from radial.stream_ink_sheet import unpack
from radial.stream_page_fill import page_of

ENTRY = "radial/compact_glyphs.py"
PATH = Path("evidence/stream-v1/page-encoder/impressions")
SRC = PATH / "interface/examples"
OUT = PATH / "short/tail/package"
EXAMPLES = ("moon", "oracle", "opaque")
RUNNER = r"""
import sys,pathlib,os,runpy,resource,json,site
root=pathlib.Path.cwd()
blocked=pathlib.Path(sys.argv[1]).resolve()
opened=set()
sys.path.insert(0,site.getusersitepackages())
sys.path.insert(0,str(root))
def audit(event,args):
    if event=="open":
        filename=args[0]
        if isinstance(filename,(bytes,str,os.PathLike)):
            p=pathlib.Path(os.fsdecode(filename)).resolve()
            if p.is_relative_to(blocked):
                raise RuntimeError("Read outside public subset")
            if p.is_relative_to(root) and p.is_file():
                opened.add(p.relative_to(root).as_posix())
    if event in ("socket.connect","socket.getaddrinfo"):
        raise RuntimeError("Unexpected network access")
sys.addaudithook(audit)
sys.argv=sys.argv[2:]
runpy.run_module('radial.compact_glyphs',run_name="__main__")
for module in tuple(sys.modules.values()):
    filename=vars(module).get("__file__") if module is not None else None
    if not filename:continue
    p=pathlib.Path(filename).resolve()
    if p.is_relative_to(blocked):
        raise RuntimeError("Import outside release")
    if p.is_relative_to(root) and p.is_file():
        opened.add(p.relative_to(root).as_posix())
print(json.dumps({"opened":sorted(opened),"rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
"""


def digest(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def stage(base):
    book = small.HERE
    references = [
        small.WEIGHTS,
        small.BANK,
        PATH.parent / "ink-replay.json",
        PATH / "preflight.json",
        book / "result.json",
        book / "admission.json",
        book / "sources.json",
        book / "frequent.json",
        book / "tail/result.json",
        book / "tail/sources.json",
        book / "tail/freeze.json",
        PATH.parents[1] / "assistant/model.json",
        Path("models/glyph-stream/bytes.json"),
        Path("models/glyph-stream/tiles/manifest.json"),
        Path("models/glyph-stream/tiles/palette.bin"),
    ]
    for src in [*references, *Path("radial").rglob("*.py"), *(SRC / k / "raw.png" for k in EXAMPLES)]:
        if src.is_symlink() or not src.is_file():
            raise ValueError(src)
        file = base / src
        file.parent.mkdir(exist_ok=True, parents=True)
        try:
            os.link(src, file)
        except OSError:
            shutil.copyfile(src, file)
    return set(map(str, references))


def compare(base, label, packet):
    source = SRC / label / "raw.png"
    output = "test-" + label + ("-e" if packet else "-p")
    args = [
        sys.executable,
        "-I",
        "-B",
        "-c",
        RUNNER,
        str(Path.cwd()),
        ENTRY,
        "--ink",
        str(source),
        "--output",
        output,
    ]
    if packet:
        args.append("--packet")
    start = perf_counter()
    p = subprocess.run(args, cwd=base, capture_output=True, text=True, timeout=60)
    if p.returncode:
        raise RuntimeError(p.stderr)
    elapsed = perf_counter() - start
    report, check = [json.loads(v) for v in p.stdout.splitlines()]
    folder = base / output
    assert report == json.loads((folder / "result.json").read_bytes())
    assert report["release"] == small.DECISION and report["positions"] is None
    assert set(report["views"]) == {"original", "printed"}
    assert all(digest(folder / file) == key for file, key in report["files"].items())
    assert (folder / "original/ink.png").read_bytes() == source.read_bytes()
    for k, v in report["views"].items():
        assert "reading" not in v
        image = folder / k / "ink.png"
        view = page_of(image.read_bytes())
        assert v["ink_sha256"] == digest(image)
        assert v["visual"] == view.fingerprint
        assert unpack((folder / k / "answer.html").read_bytes()) == view
        assert packet == (folder / k / "answer.eqg").exists()
    # File inventory excludes the just-written deliverables read before atomic rename.
    used = set()
    for q in check["opened"]:
        if q.startswith("tmp") and "/projection/" in q:
            assert q.split("/projection/", 1)[-1] in report["files"]
        elif q != str(source):
            used.add(q)
    assert all(not f.startswith(".local/") for f in used)
    return folder, report, dict(seconds=elapsed, rss_kib=check["rss"]), used


def main():
    if OUT.exists() or not __debug__:
        raise ValueError("Require an unused output directory and active validation")
    with TemporaryDirectory(dir=Path.cwd().parent, prefix=".es-public-") as td:
        base = Path(td).resolve()
        assets = stage(base)
        receipt = {}
        payload = {}
        used = set()
        for k in EXAMPLES:
            parent, a, pa, seen = compare(base, k, False)
            _, b, pb, additional = compare(base, k, True)
            assert {j: v for j, v in a.items() if j != "files"} == {
                j: v for j, v in b.items() if j != "files"
            }
            assert seen <= additional, seen - additional
            used.update(additional)
            receipt[k] = dict(source=digest(SRC / k / "raw.png"), without=pa, packet=pb, result=b)
            payload[k] = (parent / "printed/ink.png").read_bytes()
            print(k, b["physical_addresses"], b["image_log_probabilities"], pa, pb, flush=True)
        assert assets <= used
        assert ENTRY in used
        inventory = {k: dict(bytes=Path(k).stat().st_size, sha256=digest(k)) for k in sorted(used)}
        assert all(digest(base / k) == v["sha256"] for k, v in inventory.items())
    OUT.mkdir()
    for k, v in payload.items():
        (OUT / (k + ".png")).write_bytes(v)
    report = dict(
        code=digest(__file__),
        receipt=small.DECISION,
        bytes=sum(v["bytes"] for v in inventory.values()),
        files=inventory,
        cases=receipt,
    )
    result = OUT / "clean-install.json"
    result.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(digest(result), report["bytes"], len(used))


if __name__ == "__main__":
    main()
