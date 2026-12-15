"""Build reproducibly, install offline and test the named readers through the package."""

from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.metadata import version
from zipfile import ZipFile
import json
import sys
from time import perf_counter
from research import check_ilm_distribution as prior
from research.publish_ilm_pen import BASE, publish, digest
from research.emit_stream_inline import cpu, receipt

HOME = BASE / "readers"
PLAN = "b21b0f1b2711a4437bc6c00dd65e8f518b9386dd955426ace9034b078eb3c412"
FIRST = "f4e8db1cb39915e616bccacd12b6a5104dc5b512e7a3e849fd7e9fb865c47cf1"
PROBE = Path("research/probe_ilm_readers.py")
PIP = prior.PY + ["-m", "pip"]
BINDINGS = [
    PROBE,
    Path("research/check_ilm_readers.py"),
    prior.REPLAY,
    prior.CHECK,
    Path("build_ilm.py"),
    Path("pyproject.toml"),
    Path("requirements-ink.txt"),
    *Path("equisymbol").glob("*.py"),
    Path("radial/stream_budget_cpu.cpp"),
    Path("radial/ilm/competition.py"),
    Path("radial/ilm/budget.py"),
]


def build(location, i):
    dest = location / f"package-{i}"
    prior.spawn(
        [
            *PIP,
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--no-index",
            "-w",
            str(dest),
            str(prior.TREE),
        ],
        location,
    )
    (file,) = dest.glob("*.whl")
    return file


def hashes():
    return {str(f): digest(f) for f in BINDINGS}


def main(target):
    start = perf_counter()
    cgroup = cpu()
    assert __debug__ and digest(HOME / "verification.md") == PLAN
    assert digest(BASE / "isolation.json") == FIRST
    first = json.loads((BASE / "isolation.json").read_bytes())
    destination = Path(target).resolve()
    assert (
        destination.is_dir()
        and digest(destination / first["archive"]["path"]) == first["archive"]["sha256"]
    )
    bound = hashes()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        assert not work.is_relative_to(prior.TREE)
        a, b = [build(work, i) for i in range(2)]
        assert a.name == "equisymbol_ilm-0.2.0-py3-none-any.whl" and a.read_bytes() == b.read_bytes()
        pkg = work / "installed"
        prior.spawn(
            [*PIP, "install", "--no-index", "--no-deps", "--no-compile", "--target", str(pkg), str(a)],
            work,
        )
        meta = prior.inspect(a, pkg)
        print(meta, flush=True)
        with ZipFile(a) as z:
            for name in (
                "budget.py",
                "competition.py",
                "exchange.py",
                "runtime.py",
                "learning.py",
                "radial/stream_budget_cpu.cpp",
                "models/glyph-stream/swaps/worst.safetensors",
                "models/glyph-stream/landmarks/budget.safetensors",
            ):
                assert "equisymbol/" + name in z.namelist()
        data = work / "inputs"
        data.mkdir()
        library = prior.probe(prior.TREE, data, PROBE)
        local = prior.probe(pkg, data, PROBE)
        assert local == library, [key for key in library if library[key] != local.get(key)]
        print("Readers", sorted(local["readers"]), flush=True)
        original = prior.roster(prior.BOOK, "fit")[0]
        with prior.fitz.open(prior.AYTO) as doc:
            prior.render(doc[original["pdf_page"] - 1], original).save(data / "book.png")
        assert digest(data / "book.png") == first["inputs"]["photo"]
        (data / "examples.jsonl").write_bytes(prior.COURSE.read_bytes())
        old = prior.probe(prior.TREE, data)
        new = prior.probe(pkg, data)
        training = new.pop("training")
        files = new.pop("opened")
        old.pop("opened")
        if old != new or new != first["matching"]:
            raise ValueError(
                "Different earlier release probes",
                [k for k in old if old[k] != new.get(k) or old[k] != first["matching"].get(k)],
            )
        assert training == first["train"]
        external = prior.tokenizer(work, pkg)
        assert external == first["external"]
        assert hashes() == bound
        result = dict(
            plan=PLAN,
            previous=FIRST,
            archive=meta,
            identical_builds=2,
            matching=local,
            photograph=first["inputs"],
            legacy_outputs=True,
            train=training,
            external=external,
            dependencies={k: version(k) for k in first["dependencies"]},
            legacy_files=files,
            code=bound,
            cost=receipt(cgroup, start),
        )
        publish(destination / a.name, a.read_bytes())
        assert digest(destination / a.name) == meta["sha256"]
        publish(
            HOME / "isolation.json",
            (
                json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
            ).encode(),
        )
        print(digest(HOME / "isolation.json"), result["cost"])


if __name__ == "__main__":
    main(sys.argv[1])
