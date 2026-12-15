"""Build, isolate and compare the 0.4.0 open alphabet with all three previous releases."""

from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.metadata import version
from zipfile import ZipFile
import json
import sys
from time import perf_counter
from research import check_ilm_documents as previous_check
from research.publish_ilm_pen import BASE, publish, digest
from research.emit_stream_inline import cpu, receipt

from research.probe_ilm_alphabet import RESULT, CORE
from research.verify_ilm_alphabet import RESULT as RECOUNT
from research.check_ilm_documents import prior, PIP, build, FIRST, SECOND, PROBE, EXTRA

before = previous_check.before
HOME = previous_check.HOME / "alphabet"
PLAN = "5baf4e5269d54bbd1ebe1d364bca2bfe8f3105f9c225c922214f9f6f006f1670"
THIRD = "e87a185e404cc7cd61333a0405c1323e9a5b3564cdf72993d9ebedb74d044721"
OPEN = Path("research/probe_ilm_release.py")
BINDINGS = [
    *previous_check.BINDINGS,
    *(Path(p) for p in CORE),
    OPEN,
    Path(__file__),
    Path("equisymbol/impressions.py"),
    Path("equisymbol/alphabet.py"),
    Path("radial/ilm/mark_learning.py"),
]


def hashes():
    return {str(f): digest(f) for f in BINDINGS}


def main(target, result_pin, recount_pin):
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
    assert digest(previous_check.HOME / "isolation.json") == THIRD
    third = json.loads((previous_check.HOME / "isolation.json").read_bytes())
    assert (
        third["previous"] == SECOND
        and digest(destination / third["archive"]["path"]) == third["archive"]["sha256"]
    )
    assert digest(RESULT) == result_pin and digest(RECOUNT) == recount_pin
    assert json.loads(RECOUNT.read_bytes())["result"] == result_pin
    choice = json.loads(RESULT.read_bytes())["bindings"]
    approved = choice["weights"] if choice["qualified"] else None
    bound = hashes()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        assert not work.is_relative_to(prior.TREE)
        a, b = [build(work, i) for i in range(2)]
        assert a.name == "equisymbol_ilm-0.4.0-py3-none-any.whl" and a.read_bytes() == b.read_bytes()
        pkg = work / "installed"
        prior.spawn(
            [*PIP, "install", "--no-index", "--no-deps", "--no-compile", "--target", str(pkg), str(a)],
            work,
        )
        meta = prior.inspect(a, pkg)
        print(meta, flush=True)
        with ZipFile(a) as z:
            expected = (
                ["equisymbol/models/glyph-stream/impressions/" + choice["choice"] + ".safetensors"]
                if approved
                else []
            )
            assert [k for k in z.namelist() if "/impressions/" in k] == expected
            assert (
                not approved or __import__("hashlib").sha256(z.read(expected[0])).hexdigest() == approved
            )
            for name in (
                "alphabet.py",
                "impressions.py",
                "radial/ilm/alphabet.py",
                "radial/ilm/mark_learning.py",
                "radial/ilm/impressions.py",
                "radial/ilm/mark_encoder.py",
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
        assert docsB == third["documents"]
        extra1 = prior.probe(prior.TREE, data, OPEN)
        extra2 = prior.probe(pkg, data, OPEN)
        assert extra1 == extra2 and extra2["default"] == approved
        assert hashes() == bound
        result = dict(
            plan=PLAN,
            previous=THIRD,
            alphabet=extra2,
            print_test=result_pin,
            print_recount=recount_pin,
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
    main(*sys.argv[1:])
