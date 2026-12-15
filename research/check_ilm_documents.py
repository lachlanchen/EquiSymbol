"""Build, isolate and compare the 0.3.0 page interface with both previous releases."""

from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.metadata import version
from zipfile import ZipFile
import json
import sys
from time import perf_counter
from research import check_ilm_readers as before
from research.publish_ilm_pen import BASE, publish, digest
from research.emit_stream_inline import cpu, receipt

prior = before.prior
PIP = before.PIP
build = before.build
HOME = before.HOME / "documents"
PLAN = "db5d5d06e475f2425eeb4cfae4a442398dc50be189e0202c73bbc400ef1601db"
FIRST = before.FIRST
SECOND = "479769757993b41636aee0c89094dd1db912ae70a86092fdee157ef3f15bf604"
PROBE = before.PROBE
EXTRA = Path("research/probe_ilm_documents.py")
BINDINGS = [
    *before.BINDINGS,
    EXTRA,
    Path(__file__),
    Path("models/glyph-stream/lines/ranker.json"),
    Path("radial/stream_field_cpu.cpp"),
    *(
        Path("radial/ilm") / f
        for f in [
            "grid.py",
            "shared.py",
            "quotation.py",
            "coverage_fit.py",
            "overlap.py",
            "evidence.py",
            "neighbourhood.py",
        ]
    ),
]


def hashes():
    return {str(f): digest(f) for f in BINDINGS}


def main(target):
    start = perf_counter()
    cgroup = cpu()
    assert __debug__ and digest(HOME / "verification.md") == PLAN
    assert digest(BASE / "isolation.json") == FIRST
    first = json.loads((BASE / "isolation.json").read_bytes())
    previous = before.HOME / "isolation.json"
    assert digest(previous) == SECOND
    second = json.loads(previous.read_bytes())
    assert second["previous"] == FIRST
    destination = Path(target).resolve()
    assert digest(destination / second["archive"]["path"]) == second["archive"]["sha256"]
    assert (
        destination.is_dir()
        and digest(destination / first["archive"]["path"]) == first["archive"]["sha256"]
    )
    bound = hashes()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        assert not work.is_relative_to(prior.TREE)
        a, b = [build(work, i) for i in range(2)]
        assert a.name == "equisymbol_ilm-0.3.0-py3-none-any.whl" and a.read_bytes() == b.read_bytes()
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
                "documents.py",
                "jepa.py",
                "radial/stream_field_cpu.cpp",
                "radial/ilm/shared.py",
                "radial/ilm/grid.py",
                "models/glyph-stream/lines/ranker.json",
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
        assert library == second["matching"]
        local = prior.probe(pkg, data, PROBE)
        assert local == library, [key for key in library if library[key] != local.get(key)]
        print("Readers", sorted(local["readers"]), flush=True)
        original = prior.roster(prior.BOOK, "fit")[0]
        with prior.fitz.open(prior.AYTO) as doc:
            prior.render(doc[original["pdf_page"] - 1], original).save(data / "book.png")
        assert digest(data / "book.png") == first["inputs"]["photo"]
        (data / "examples.jsonl").write_bytes(prior.COURSE.read_bytes())
        docsA = prior.probe(prior.TREE, data, EXTRA)
        docsB = prior.probe(pkg, data, EXTRA)
        assert docsA == docsB, [k for k in docsA if docsA[k] != docsB.get(k)]
        assert docsB["photo"]["ink"] == first["matching"]["book"]["ink"]
        print("Document", docsB["grid"], docsB["gradient"], flush=True)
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
            previous=SECOND,
            documents=docsB,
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
        assert result["cost"]["swap_bytes"] == 0 and result["cost"]["seconds"] < 1800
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
