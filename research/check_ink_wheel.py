"""Install two deterministic builds, replay the writer without a training tree.

Pass base or future, followed by the external joint translation digest.
Raw questions, responses and case records stay private.
"""

from __future__ import annotations

from base64 import urlsafe_b64encode
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
import shutil
import subprocess
import sys
from zipfile import ZipFile

from equisymbol.continuation import Continuation
from radial.ilm import redraw
from radial.stream_folio import Folio, Glyph
from radial.stream_ink_sheet import sheet
from research.glyph_law import inputs as src, emit, reentry
from research.glyph_law.future import emit as student
from research.line_eye import sources as printed
from research.probe_ink_wheel import probe, signature
from research.check_ink_view import watch
from research.stream_legend import read, sha, write
import build_ilm as pkg

PUBLIC = Path(
    "evidence/stream-v1/ilm/distribution/readers/documents/alphabet/relations/desk/pipeline/checkpoint"
)
LOCAL = Path(".local/stream-v1/ilm/checkpoint")
VALIDATION = "2e646e785d626bbbf9a0d0eb739a9cd8d46698b7c067a92bc2a44e045d5b562c"
MARK = Path("evidence/stream-v1/ancient/chronicle/faces/example/water-first.png")
PHOTO = "a91ea15d2232cc6e192db23bb7c57c310980756d1f99a1df5c56dcd2caced63d"
PARENT = Path("research/probe_ink_wheel.py")
PY = [sys.executable, "-I", "-B"]
BOOT = "import sys,runpy,site,os;sys.path[:0]=[os.path.abspath('package'),site.getusersitepackages()];"


def audit(wheel, path):
    with ZipFile(wheel) as z:
        names = z.namelist()
        assert not z.testzip() and len(names) == len(set(names))
        (listing,) = [x for x in names if x.endswith(".dist-info/RECORD")]
        remain = set(names)
        manifest = json.loads(z.read("equisymbol/manifest.json"))
        for name, digest, size in csv.reader(z.read(listing).decode().splitlines()):
            remain.remove(name)
            key = Path(name)
            assert not key.is_absolute() and not (
                {"..", "research", "training", ".local"} & set(key.parts)
            )
            raw = z.read(name)
            if name == listing:
                assert not digest and not size
                continue
            assert int(size) == len(raw)
            assert digest == "sha256=" + urlsafe_b64encode(sha256(raw).digest()).decode().rstrip("=")
            assert (path / key).read_bytes() == raw and str(Path.cwd()).encode() not in raw
            if key.parts[0] == "equisymbol" and name != "equisymbol/manifest.json":
                assert manifest.pop(str(key.relative_to("equisymbol"))) == dict(
                    bytes=len(raw), sha256=sha256(raw).hexdigest()
                )
            if name.endswith(".html"):
                if name == "equisymbol/ink_view.html":
                    assert raw == (Path(name)).read_bytes() and raw.count(b"%%REPORT%%") == 1
                else:
                    assert (
                        raw.startswith(b'<script type="application/json"') and raw.count(b"<script") == 1
                    )
        assert not remain and not manifest
        seen = {str(f.relative_to(path)): f.stat().st_size for f in path.rglob("*") if f.is_file()}
        extra = set(seen) - set(names)
        assert all(
            f.startswith(pkg.INFO) and Path(f).name in ("INSTALLER", "REQUESTED", "direct_url.json")
            for f in extra
        )
        return dict(
            filename=wheel.name,
            members=len(names),
            archive=wheel.stat().st_size,
            digest=sha(wheel),
            bytes=sum(a.file_size for a in z.infolist()),
            installed=sum(seen.values()),
            extras=sorted(extra),
            manifest=sha(path / "equisymbol/manifest.json"),
        )


def invoke(cmd, folder):
    start = perf_counter()
    p = subprocess.run([*PY, *cmd], cwd=folder, capture_output=True, timeout=360)
    if p.returncode:
        # Errors can contain original language. Keep subprocess diagnostics private.
        details = LOCAL / "diagnostics"
        details.mkdir(exist_ok=True, parents=True)
        file = details / (sha256(p.stderr).hexdigest() + ".stderr")
        file.write_bytes(p.stderr)
        raise RuntimeError("Check private command receipt", file.name)
    return p.stdout, perf_counter() - start


def package(root):
    folder = root / "package"
    pins = []
    for i in range(2):
        part = root / f"make{i}"
        part.mkdir()
        invoke(
            [
                "-m",
                "pip",
                "wheel",
                "--no-index",
                "--no-cache-dir",
                "--no-build-isolation",
                "--no-deps",
                "-w",
                str(part),
                str(Path.cwd()),
            ],
            root,
        )
        disk = part / pkg.FILENAME
        pins.append(sha(disk))
    assert pins[0] == pins[1]
    invoke(
        [
            "-m",
            "pip",
            "install",
            "--no-index",
            "--no-cache-dir",
            "--no-deps",
            "--no-compile",
            "--target",
            str(folder),
            str(disk),
        ],
        root,
    )
    return dict(audit(disk, folder), builds=pins), disk


def inputs(root, questions):
    q = questions[0]
    assert reentry.selection(questions)[q["id"]] == dict(corpus="opus", target="en", index=0)
    prompt = root / "q.json"
    write(prompt, dict(typed=q["prompt"], tokens=q["tokens"][2:-2]))
    page = emit.external.page(q).page
    visible = Folio(tuple(g for g in page.positions if isinstance(g, Glyph)))
    (root / "q.html").write_bytes(sheet(visible))
    assert sha(MARK) == "ac33283ac302b93c547fe3522fd825df66c54cab4cccec13c105b8d366fa333e"
    shutil.copyfile(MARK, root / "mark.png")
    case, raw = next(
        (r, p) for r, p in printed.impressions(PHOTO) if r["language"] == 0 and r["face"] == "regular"
    )
    (root / "print.png").write_bytes(raw)
    return dict(
        question=q["id"],
        image=sha(root / "q.html"),
        input=sha(prompt),
        photograph=case["png"],
        shape=sha(MARK),
    )


def projected(source, version):
    assert source["views"] == version["views"]
    assert source["replies"] == version["replies"]
    return dict(
        sources=source["views"],
        replies=source["replies"],
        checkout=source["elapsed"],
        installed=version["elapsed"],
    )


def unaided(source, version):
    assert source["views"] == version["views"]
    expected = {
        name: {k: v for k, v in row.items() if k != "optical"} for name, row in source["replies"].items()
    }
    assert expected == version["replies"]
    return dict(replies=signature(expected), elapsed=version["elapsed"])


def fresh(root, where, pin, reference):
    out = root / "isolated"
    command = [
        "-c",
        BOOT + 'runpy.run_module("equisymbol.writer",run_name="__main__")',
        "--weights",
        str(where),
        "--sha256",
        pin,
        "--projection",
        str(redraw.FOLDER / "projection.safetensors"),
        "--question-ink",
        str(root / "q.html"),
        "--maximum",
        "64",
        "--output",
        str(out),
    ]
    raw, wall = invoke(command, root)
    reply = json.loads(raw)
    assert reply == read(out / "result.json")
    assert reply["question"]["fingerprint"] == reference["views"]["question"]
    entry = reference["replies"]["typed"]
    assert reply["stop"] == entry["stop"]
    new = reply["suffix"]
    assert signature(new["origins"]) == entry["source"]
    assert new["fingerprint"] == reply["history"] == entry["visual"]["ink"]
    assert signature(new["boundaries"]["events"]) == entry["visual"]["events"]
    labels = new["readings"]
    assert (
        signature(labels["cells"]) == entry["spelling"]
        and signature(labels["token_ids"]) == entry["tokens"]
    )
    assert signature([labels["interpreted"], labels["confident"]]) == entry["optical"]
    verification = watch(out)
    return dict(wall=wall, receipt=sha(out / "result.json"), browser=verification)


def checkpoint(root, arm, release, owner):
    start = perf_counter()
    pin = release["release"]
    pen, count = owner.restore(arm, pin, "cpu")
    expected = redraw.WEIGHTS if arm == "address" else pen.card["weights"]
    relative = (
        redraw.FOLDER
        if arm == "address"
        else (src.LOCAL / "future" / arm if arm in student.VISUAL else src.LOCAL / arm)
    )
    path = (relative / "writer.safetensors").resolve(strict=True)
    assert sha(path) == expected
    mode = "address" if arm in ("address", "repeat") else ("dense" if arm == "dense" else "shared")
    prompt = Continuation(pen)
    load = perf_counter() - start
    want = probe(prompt, root, edit=arm == "shared")
    del prompt, pen
    launch = dict(
        file=str(path),
        pin=expected,
        projection=str(redraw.FOLDER / "projection.safetensors"),
        head=mode,
        edit=arm == "shared",
    )
    write(root / "launch.json", launch)
    body, time = invoke(["-c", BOOT + 'runpy.run_path("probe.py",run_name="__main__")', str(root)], root)
    actual = json.loads(body)
    assert actual["n"] == count["writer"]
    matched = projected(want, actual["projected"])
    standalone = unaided(want, actual["unassisted"]) if "unassisted" in actual else None
    assert (mode == "address") == (standalone is None)
    clean = None
    if arm in ("address", "shared", "dense"):
        clean = fresh(root, path, expected, want)
        shutil.rmtree(root / "isolated")
    return dict(
        release=pin,
        checkpoint=expected,
        layout=mode,
        entry=count,
        bytes=path.stat().st_size,
        original_load=load,
        installed_load=actual["load"],
        unassisted_load=actual.get("exact_load"),
        installed_seconds=time,
        process_kib=actual["projected"]["rss_kib"],
        fresh=clean,
        matched=matched,
        unassisted=standalone,
        imports=actual["modules"],
    )


def main(mode, seal):
    start = perf_counter()
    cpu = process_time()
    cg = src.bounds(6, False)
    assert sha(PUBLIC / "validation.md") == VALIDATION
    owners = {"base": emit, "future": student}
    owner = owners[mode]
    doc = PUBLIC / (mode + ".json")
    dest = LOCAL / mode
    if doc.exists() or dest.exists():
        raise FileExistsError("Preserve signed release trials")
    reg, releases = owner.check("translations", seal)
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        assert not root.is_relative_to(Path.cwd())
        inventory, path = package(root)
        question = inputs(root, reg["translations"])
        shutil.copyfile(PARENT, root / "probe.py")
        rows = {}
        for name in owner.VISUAL:
            rows[name] = checkpoint(root, name, releases[name], owner)
            print("verified", name, flush=True)
        wheel = LOCAL / path.name
        wheel.parent.mkdir(parents=True, exist_ok=True)
        if wheel.exists():
            assert sha(wheel) == inventory["digest"]
        else:
            shutil.copyfile(path, wheel)
        versions = {
            k: version(k)
            for k in ("numpy", "torch", "pillow", "safetensors", "scipy", "tokenizers", "playwright")
        }
        record = dict(
            seal=seal,
            mode=mode,
            versions=versions,
            inventory=inventory,
            protocol=VALIDATION,
            cases=question,
            checks=rows,
            projection_bytes=(redraw.FOLDER / "projection.safetensors").stat().st_size,
            code={
                str(k): sha(k)
                for k in (
                    PARENT,
                    __file__
                    if not Path(__file__).is_absolute()
                    else Path(__file__).relative_to(Path.cwd()),
                    "build_ilm.py",
                    "research/check_ink_view.py",
                    "pyproject.toml",
                )
            },
            seconds=perf_counter() - start,
            parent_cpu=process_time() - cpu,
            peak=int((cg / "memory.peak").read_text()),
            cpu_stat=(cg / "cpu.stat").read_text(),
            swap_peak=int((cg / "memory.swap.peak").read_text()),
        )
        assert record["swap_peak"] == 0
        write(doc, record)
    print("terminal", sha(doc), len(rows), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
