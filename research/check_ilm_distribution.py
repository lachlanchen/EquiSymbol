"""Verify an installed visual-language kit against the original independent assets."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from time import perf_counter
from importlib.metadata import version
import platform
import csv
from base64 import urlsafe_b64encode
import json
import subprocess
import os
import sys

from research.ilm_book_addresses import AYTO, fitz, roster, render
from research.publish_ilm_pen import BASE, PLAN, digest, publish

PIN = "83541ae686b1f8d6f2a4544b3778e8cba91a0545fea4e274994599ccedb2bca7"
BOOK = "3380e9c8b43348a7054506ad8a27debaf3e4e6a23d1fd0f2af361b55a26cfe26"
CHECK = Path("research/check_ilm_distribution.py")
REPLAY = Path("research/probe_ilm_installation.py")
COURSE = BASE.parent / "adapt/examples.jsonl"
TREE = Path.cwd()
PY = [sys.executable, "-I", "-B"]


def spawn(cmd, folder, *, stdin=None):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"FONTCONFIG_FILE", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PWD", "OLDPWD"}
    }
    env.update(PIP_NO_INDEX="1", PIP_NO_CACHE_DIR="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    return subprocess.run(
        cmd, input=stdin, check=True, cwd=folder, env=env, stdout=subprocess.PIPE
    ).stdout


def verify_records(read, names):
    (record,) = (x for x in names if x.endswith(".dist-info/RECORD"))
    remaining = set(names)
    for key, checksum, size in csv.reader(read(record).decode().splitlines()):
        remaining.remove(key)
        if key == record:
            assert not checksum and not size
        else:
            data = read(key)
            assert (
                int(size) == len(data)
                and checksum
                == "sha256=" + urlsafe_b64encode(sha256(data).digest()).rstrip(b"=").decode()
            )
    assert not remaining


def inspect(path, installed):
    with ZipFile(path) as z:
        assert z.testzip() is None and len(set(z.namelist())) == len(z.namelist())
        verify_records(z.read, z.namelist())
        on_disk = [str(f.relative_to(installed)) for f in installed.rglob("*") if f.is_file()]
        verify_records(lambda name: (installed / name).read_bytes(), on_disk)
        additions = set(on_disk).difference(z.namelist())
        assert all(
            Path(k).parent.name.endswith(".dist-info")
            and Path(k).name in ("REQUESTED", "INSTALLER", "direct_url.json")
            for k in additions
        )
        manifest = json.loads(z.read("equisymbol/manifest.json"))
        total = 0
        for f in z.infolist():
            key = Path(f.filename)
            assert not key.is_absolute() and not (
                {"..", ".git", ".local", "research", "private-records", "training"} & set(key.parts)
            )
            raw = z.read(f.filename)
            assert str(TREE).encode() not in raw
            if not f.filename.endswith(".dist-info/RECORD"):
                assert raw == (installed / key).read_bytes(), f.filename
            if key.parts[0] == "equisymbol" and f.filename != "equisymbol/manifest.json":
                meta = manifest.pop(str(key.relative_to("equisymbol")))
                assert meta == dict(bytes=len(raw), sha256=sha256(raw).hexdigest())
            if key.suffix == ".html":
                assert raw.startswith(b'<script type="application/json"') and raw.count(b"<script") == 1
            total += len(raw)
        assert not manifest, sorted(manifest)
        files = sorted(f for f in installed.rglob("*") if f.is_file())
        return dict(
            path=path.name,
            sha256=digest(path),
            archive=path.stat().st_size,
            unpacked=total,
            members=len(z.namelist()),
            installed=sum(f.stat().st_size for f in files),
            installed_files=len(files),
            manifest=digest(installed / "equisymbol/manifest.json"),
        )


def probe(where, inputs, script=REPLAY):
    with TemporaryDirectory() as folder:
        return json.loads(
            spawn([*PY, "-", str(where), str(TREE), str(inputs)], folder, stdin=script.read_bytes())
        )


def tokenizer(folder, pkg):
    raw = TREE / ".local/multimodal/base/tokenizer.json"
    if not raw.is_file():
        return None
    script = b"""
import sys,site,io,json
from pathlib import Path
from contextlib import redirect_stdout
sys.path[:0]=[sys.argv[1],site.getusersitepackages()]
from equisymbol import ILM,TokenBridge
from equisymbol.__main__ import main
table=TokenBridge.qwen(sys.argv[2])
net=ILM()
mixed=net.stream('Ab \\u6c34 E\\u0301 \\u4e2d\\u56fd\\U00020bb7  \\u65e9\\u4e0a\\u597d')
codes=table.project(mixed)
assert net.stream(table.pieces(codes)).fingerprint==mixed.fingerprint
q="When does the ferry leave?"
p="The ferry leaves at noon."
Path("q").write_text(json.dumps(table.project(net.stream(q))))
Path("p").write_text(json.dumps(table.project(net.stream(p))))
sys.argv=["equisymbol","read","--qwen-tokenizer",sys.argv[2],"--source-qwen","p",
          "--question-qwen","q","--qwen-output","--output","bridge"]
with redirect_stdout(io.StringIO()):
    main()
r=json.loads(Path("bridge/answer.json").read_text())
assert r["projection"]["text"]=="noon"
assert r["visual"]==net.read(q,p).visual.fingerprint
assert table.pieces(r["projection"]["qwen_ids"]).text=="noon"
assert "torch" not in sys.modules and "transformers" not in sys.modules
print(json.dumps(dict(answer=r["visual"],mixed=mixed.fingerprint,ids=len(codes))))
"""
    record = json.loads(spawn([*PY, "-", str(pkg), str(raw)], folder, stdin=script))
    return dict(record, tokenizer=digest(raw), external=True)


def main(path):
    start = perf_counter()
    if not __debug__ or digest(BASE / "protocol.md") != PLAN or digest(BASE / "printer.json") != PIN:
        raise ValueError("Require the complete publication check")
    if len(os.sched_getaffinity(0)) != 1 or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Verify on one CPU with no visible accelerators")
    target = Path(path).resolve()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        assert not work.is_relative_to(TREE)
        builds = []
        for i in range(2):
            dest = work / f"wheel-{i}"
            spawn(
                [
                    *PY,
                    "-m",
                    "pip",
                    "wheel",
                    "--no-deps",
                    "--no-build-isolation",
                    "--no-index",
                    "-w",
                    str(dest),
                    str(TREE),
                ],
                work,
            )
            (file,) = dest.glob("*.whl")
            builds.append(file)
        a, b = builds
        assert a.read_bytes() == b.read_bytes()
        pkg = work / "installed"
        spawn(
            [
                *PY,
                "-m",
                "pip",
                "install",
                "--no-index",
                "--no-deps",
                "--no-compile",
                "--target",
                str(pkg),
                str(a),
            ],
            work,
        )
        meta = inspect(a, pkg)
        print("verified", meta, flush=True)
        inputs = work / "inputs"
        inputs.mkdir()
        first = roster(BOOK, "fit")[0]
        with fitz.open(AYTO) as doc:
            render(doc[first["pdf_page"] - 1], first).save(inputs / "book.png")
        (inputs / "examples.jsonl").write_bytes(COURSE.read_bytes())
        old = probe(TREE, inputs)
        print("restored", old["book"], flush=True)
        new = probe(pkg, inputs)
        train = new.pop("training")
        files = new.pop("opened")
        old.pop("opened")
        assert old == new, sorted(k for k in old if old[k] != new.get(k))
        table = tokenizer(work, pkg)
        result = dict(
            protocol=PLAN,
            printer=PIN,
            source=digest(CHECK),
            probe=digest(REPLAY),
            builder=digest(Path("build_ilm.py")),
            pyproject=digest(Path("pyproject.toml")),
            requirements=digest(Path("requirements-ink.txt")),
            version=platform.python_version(),
            dependencies={
                k: version(k)
                for k in (
                    "pip",
                    "numpy",
                    "pillow",
                    "safetensors",
                    "opencv-python-headless",
                    "regex",
                    "cffi",
                    "tiktoken",
                    "torch",
                    "tokenizers",
                )
            },
            archive=meta,
            identical_builds=2,
            inputs=dict(
                book=BOOK,
                page=first["pdf_page"],
                source=first["source"],
                photo=digest(inputs / "book.png"),
            ),
            matching=old,
            train=train,
            external=table,
            observed_package_files=files,
        )
        target.mkdir(exist_ok=True, parents=True)
        publish(target / a.name, a.read_bytes())
        assert digest(target / a.name) == meta["sha256"]
    resultfile = BASE / "isolation.json"
    publish(
        resultfile,
        (
            json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        ).encode(),
    )
    print(digest(resultfile), train["weights"], table, perf_counter() - start)


if __name__ == "__main__":
    main(sys.argv[1])
