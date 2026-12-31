"""Measure the original and standalone constructors in fresh processes."""

from __future__ import annotations
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import msgpack

from . import study as s
from .study import c

DIRECT = "direct"
OLD = "original"


def inputs(pin):
    from research.turn_memory import delivery as examples
    from research.two_questions import reserve, emit

    v = reserve.s.read("source", pin)
    docs = reserve.sources(v)
    font = examples.Print("en")
    simple = []
    extended = []
    for case in examples.readings():
        variants = [
            examples.make(font, w) for w in [case["passage"], *case["questions"]]
        ]
        for i, j in ((0, 0), (1, 1), (2, 2), (3, 0), (3, 3)):
            simple.append([variants[0][i], [row[j] for row in variants[1:]]])
    assert len(simple) == 15 and sum(len(y) for _, y in simple) == 75
    fonts = emit.font_bank()
    indexes = []
    with ZipFile(reserve.RAW) as images:
        for source in reserve.NAMES:
            cases = [i for i, row in enumerate(docs) if row["key"] == source][:8]
            assert len(cases) == 8
            for i in cases:
                record = docs[i]
                indexes.append(i)
                for face in reserve.FACES:
                    paper = images.read(record["media"][face])
                    wrong = images.read(docs[record["donor"]]["media"][face])
                    assert paper != wrong
                    requests = record["questions"]
                    assert len(requests) == 2
                    pictures = [
                        emit.printq(fonts[source[:2], face], x) for x in requests
                    ]
                    extended.extend(
                        [
                            [paper, requests],
                            [paper, list(reversed(requests))],
                            [paper, pictures],
                            [wrong, requests],
                        ]
                    )
    assert len(extended) == 256 and len(set(indexes)) == 32
    # The cold input is common and completely separate from the timing of the 75 demonstrations.
    cold = [simple[0][0], simple[0][1][:1]]
    return [[cold], [cold, *simple, *extended]], indexes


def programs():
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "equisymbol", "radial", "research"], text=True
    ).split("\0")
    keep = {
        p: c.sha(p)
        for p in names
        if p and Path(p).suffix in (".py", ".cpp", ".h", ".c", ".cu")
    }
    assert all(
        k in keep
        for k in (
            "research/direct_reader/worker.py",
            "equisymbol/follow_page.py",
            "equisymbol/direct_reader.py",
        )
    )
    return keep


def attach(root, name, pin):
    local = Path(name)
    assert (
        not local.is_absolute()
        and ".." not in local.parts
        and local.is_file()
        and not local.is_symlink()
    )
    assert c.sha(local) == pin
    dest = root / local
    dest.parent.mkdir(parents=True, exist_ok=True)
    assert not dest.exists()
    os.link(local, dest)
    assert dest.samefile(local)


def isolated(root, index, item, build, backend, source):
    assert backend in (OLD, DIRECT)
    root.mkdir(mode=0o700)
    (root / "home").mkdir()
    paths = dict(source)
    extras = item["files"].copy()
    if backend == OLD:
        extras.update(build["earlier"])
    else:
        paths[str(index.relative_to(s.REPOSITORY))] = build["index"]
    for k, v in extras.items():
        paths[k] = v["sha256"]
    for k, pin in paths.items():
        attach(root, k, pin)
    if backend == DIRECT:
        assert all(not (root / k).exists() for k in build["earlier"])
        assert not any(
            (root / x).exists() for x in ("data", ".git", "paper", "datasets")
        )
    assert len([p for p in root.rglob("*") if p.is_file()]) == len(paths)


def guard(root, index, item, build):
    """Hide one link in the isolated checkout. Never alter its bytes."""
    from equisymbol import direct_reader as reader

    src = reader.ROOT
    try:
        reader.ROOT = root
        manifest = root / index.relative_to(s.REPOSITORY)
        try:
            reader.read(manifest, pin="0" * 64)
        except ValueError:
            pass
        else:
            raise AssertionError("Unverified release")
        asset = root / item["parts"]["state"]
        asset.unlink()
        try:
            reader.read(manifest, pin=build["index"])
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("Missing model")
        name = item["parts"]["state"]
        attach(root, name, item["files"][name]["sha256"])
        assert reader.read(manifest, pin=build["index"]) == item
    finally:
        reader.ROOT = src


def run(directory, net, backend, item, request, blob):
    env = os.environ.copy()
    # Isolated HOME, no user-site search and no Python startup files. The
    # same required third-party wheels are available to both isolated roots.
    import site

    root = Path(site.getusersitepackages())
    library = directory.parent / "python"
    library.mkdir(exist_ok=True)
    packages = (
        "PIL",
        "cffi",
        "cv2",
        "defusedxml",
        "orjson",
        "pydot",
        "regex",
        "safetensors",
        "tiktoken",
        "tiktoken_ext",
    )
    wheels = ("pillow", "cffi", "opencv_python_headless", *packages[3:-1])
    names = set(packages)
    for name in wheels:
        names.add(name + ".libs")
        names.update(p.name for p in root.glob(name + "-*.dist-info"))
    names.update(p.name for p in root.glob("_cffi_backend.*.so"))
    for name in sorted(names):
        src = root / name
        if not src.exists():
            continue
        dest = library / name
        if not dest.exists():
            dest.symlink_to(src, target_is_directory=src.is_dir())
        assert dest.is_symlink() and dest.resolve() == src.resolve()
    env["PYTHONPATH"] = str(library)
    env.update(
        HOME=str(directory / "home"),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        HF_HOME=str(directory / "home/huggingface"),
        HF_HUB_OFFLINE="1",
        XDG_CACHE_HOME=str(directory / "home/cache"),
        TORCH_HOME=str(directory / "home/torch"),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="-1",
    )
    cmd = [sys.executable, "-B", "-m", "research.direct_reader.worker"]
    before = perf_counter()
    result = subprocess.run(
        [*cmd, str(before), net, backend, item["index"], item["reader"], request],
        input=blob,
        cwd=directory,
        env=env,
        capture_output=True,
        timeout=5400,
    )
    end = perf_counter()
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-2900:])
    v = json.loads(result.stdout)
    v["process_s"] = end - before
    assert 0 < v["loaded"] < v["total"] < v["process_s"]
    return v


def summary(offers):
    return {
        k: median(v[k] for v in offers)
        for k in ("total", "process_s", "loaded", "first_seconds", "first_peak_kib")
    }


def through(v):
    marks = v["signals"]
    assert len(marks) == 587 and len(v["seconds"]) == 271
    assert not any("error" in a for a in marks[:75])
    assert all(t > 0 and math.isfinite(t) for t in v["seconds"])
    return dict(
        n=len(marks),
        errors=sum("error" in a for a in marks),
        warm_75_s=sum(v["seconds"][:15]),
        longer_512_s=sum(v["seconds"][15:]),
    )


def load_size(r):
    paths = r["code"]
    assert all(not Path(p).is_absolute() and ".." not in Path(p).parts for p in paths)
    assert sum(Path(k).stat().st_size for k in paths) == r["code_bytes"]
    return r["code_bytes"]


def main(network, created, source):
    from research.two_questions import study as tw
    from research.turn_memory import study as english
    from . import build as make

    key = network + "-verify"
    t, b = s.begin(
        key,
        s.path(network + "-build"),
        tw.path("source"),
        s.R / "verify.py",
        s.R / "worker.py",
        tw.R / "emit.py",
        tw.R / "reserve.py",
        english.R / "delivery.py",
        s.E / "follow_page.py",
        s.R / "build.py",
    )
    meta = s.read(network + "-build", created)
    index = s.path(network).resolve()
    spec = c.read(index, meta["index"])
    derived, earlier, old_path = make.catalog(network, meta["release"])
    assert derived == spec and meta["original_manifest"] == str(old_path)
    assert len(earlier) == len(spec["files"]) + len(meta["earlier"])
    # Only the inherited pen reopens this historical descriptor. A clean
    # checkout exposed the transitive read after the two indexes were sealed.
    atlas = Path("evidence/stream-v1/page-encoder/writing/whole-ink/atlas.json")
    ref = "29dd4569ff5dbb6265fdc206dd9bb170924fe25b15a2deb03ed3359dc45e5791"
    assert c.sha(atlas) == ref and str(atlas) not in earlier
    b[str(atlas)] = ref
    supplemental = {str(atlas): dict(bytes=atlas.stat().st_size, sha256=ref)}
    meta["earlier"].update(supplemental)
    meta["original_bytes"] += atlas.stat().st_size
    batches, indices = inputs(source)
    first, all_cases = [msgpack.packb(buf, use_bin_type=True) for buf in batches]
    scripts = programs()
    offers = {OLD: [], DIRECT: []}
    long = {}
    with TemporaryDirectory(dir=s.W) as tmp:
        home = Path(tmp).resolve()
        for k in offers:
            isolated(home / k, index, spec, meta, k, scripts)
        guard(home / DIRECT, index, spec, meta)
        for i, order in enumerate(((OLD, DIRECT), (DIRECT, OLD), (OLD, DIRECT))):
            for k in order:
                item = run(home / k, network, k, meta, "first", first)
                offers[k].append(item)
                print(
                    k,
                    "cold",
                    i,
                    round(item["total"], 4),
                    item["first_peak_kib"],
                    flush=True,
                )
        for k in (DIRECT, OLD):
            v = run(home / k, network, k, meta, "all", all_cases)
            long[k] = v
            print(k, "application", through(v), flush=True)
    common = long[OLD]
    assert all(
        x["first"] == common["first"] for group in offers.values() for x in group
    )
    for k in ("first", "unknown", "tensors", "signals"):
        assert long[DIRECT][k] == common[k], k
    stats = {k: summary(v) for k, v in offers.items()}
    outputs = {k: through(v) for k, v in long.items()}
    record = common["tensors"]
    packages = {k: v["software"] for k, v in long.items()}
    sizes = {k: load_size(v) + meta[k + "_bytes"] for k, v in packages.items()}
    lower = sizes[DIRECT] < sizes[OLD] and meta["direct_bytes"] < meta["original_bytes"]
    memory = stats[DIRECT]["first_peak_kib"] <= stats[OLD]["first_peak_kib"]
    no_missing = outputs[DIRECT]["errors"] == 0
    answer = lower and memory and no_missing
    location = s.W / (key + ".gz")
    assert not location.exists()
    files = {location.name: c.rows(location, [long[OLD], long[DIRECT]])}
    assert list(c.consume(location, files[location.name])) == [long[OLD], long[DIRECT]]
    c.verify(scripts)
    for k, v in packages.items():
        for p in v["code"]:
            b[p] = scripts[p]
    # Keep the physical questions, intermediate packets and individual records local.
    condensed = {
        k: [{name: v for name, v in row.items() if name != "first"} for row in group]
        for k, group in offers.items()
    }
    s.finish(
        key,
        t,
        b,
        files=files,
        index=meta["index"],
        network=network,
        build=created,
        source=source,
        summaries=stats,
        output=outputs,
        software=packages,
        cold=condensed,
        tensors=len(record["values"]),
        tensor_identity=c.digest(json.dumps(record, sort_keys=True)),
        parameters=record["count"],
        active=record["parameters"],
        novel=common["unknown"],
        comparisons=587,
        documents=len(indices),
        inherited_only=supplemental,
        loaded_bytes=sizes,
        guards=["bad_manifest", "missing_asset"],
        verified=True,
        complete=no_missing,
        qualified=answer,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
