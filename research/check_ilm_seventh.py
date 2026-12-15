"""Build twice, verify installed bytes and compare offline behaviour on the same inputs."""

from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import json
import sys
import os

from radial.ilm.tokens import vocabulary
from . import check_ilm_sixth as six
from .check_ilm_pipeline import ASK, PASSAGE, TRANSLATE, INDEX, HOME, print_it
from .emit_stream_inline import cpu, receipt

SIXTH = "9915faa4fce5f992e11a9ce0662dbdbcbc27fa711d0e47c397db076b41c3d2b6"
PLAN = "cd13f2d47c5ee66555b9efbdbcb82657f3b36f37189f5bf41fa4c85f02febb8e"
EXTRA = Path("research/probe_ilm_seventh.py")
D = six.digest
prior = six.prior


def bindings():
    return {
        **six.pins(),
        **{
            str(p): D(p)
            for p in (
                EXTRA,
                Path(__file__),
                Path("research/check_ilm_sixth.py"),
                Path("research/check_ilm_pipeline.py"),
                Path("build_ilm.py"),
                Path("pyproject.toml"),
                HOME / "distribution.md",
                *sorted(Path("equisymbol").glob("*.py")),
                *sorted(Path("radial/ilm").glob("*.py")),
                Path("models/glyph-stream/lines/center-predict.safetensors"),
                Path("models/glyph-stream/access/residual.safetensors"),
                INDEX[0],
            )
        },
    }


def main(target, interface):
    start = perf_counter()
    cg = cpu()
    assert __debug__ and not (HOME / "isolation.json").exists()
    assert D(HOME / "distribution.md") == PLAN and D(INDEX[0]) == INDEX[1]
    checks = six.read(HOME / "result.json", interface)["checks"]
    bound = bindings()
    prev = []
    dest = Path(target).resolve(strict=True)
    for home, pin in [
        (six.BASE, six.FIRST),
        (six.before.HOME, six.SECOND),
        (six.previous_check.HOME, six.THIRD),
        (six.old.HOME, six.FOURTH),
        (six.fifth.HOME, six.FIFTH),
        (six.HOME, SIXTH),
    ]:
        item = six.read(home / "isolation.json", pin)
        assert D(dest / item["archive"]["path"]) == item["archive"]["sha256"]
        assert not prev or item["previous"] == prev[-1][0]
        prev.append((pin, item))
    first, second, third, fourth, fifth, sixth = [x for _, x in prev]
    with TemporaryDirectory(dir=prior.TREE.parent) as tmp:
        work = Path(tmp)
        assert not work.is_relative_to(prior.TREE)
        a, b = [six.build(work, i) for i in range(2)]
        assert a.name == "equisymbol_ilm-0.7.0-py3-none-any.whl" and a.read_bytes() == b.read_bytes()
        pkg = work / "installed"
        prior.spawn(
            [
                *six.PIP,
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
        meta = prior.inspect(a, pkg)
        with ZipFile(a) as z, ZipFile(dest / sixth["archive"]["path"]) as last:
            shared = [
                p
                for p in last.namelist()
                if p.startswith("equisymbol/") and p != "equisymbol/manifest.json"
            ]
            assert all(z.read(p) == last.read(p) for p in shared)
            added = sorted(set(z.namelist()) - set(last.namelist()))
            assert not any(p.endswith("press-f32.safetensors") for p in added)
        print("verified", len(shared), "unchanged members", flush=True)
        data = work / "fixtures"
        data.mkdir()

        def pair(path):
            a = prior.probe(prior.TREE, data, path)
            b = prior.probe(pkg, data, path)
            assert a == b, (path, [k for k in a if a[k] != b.get(k)])
            print("paired", path, flush=True)
            return b

        assert pair(six.old.PROBE) == second["matching"] == fourth["matching"]
        original = prior.roster(prior.BOOK, "fit")[0]
        with prior.fitz.open(prior.AYTO) as doc:
            prior.render(doc[original["pdf_page"] - 1], original).save(data / "book.png")
        assert D(data / "book.png") == first["inputs"]["photo"]
        (data / "examples.jsonl").write_bytes(prior.COURSE.read_bytes())
        assert pair(six.PROBE) == sixth["relations"] == fifth["relations"]
        assert pair(six.old.OPEN) == fourth["alphabet"]
        assert pair(six.old.EXTRA) == third["documents"] == fourth["documents"]
        bare = prior.probe(prior.TREE, data)
        replay = prior.probe(pkg, data)
        assert replay.pop("training") == first["train"]
        opened = replay.pop("opened")
        bare.pop("opened")
        assert bare == replay == first["matching"] and prior.tokenizer(work, pkg) == first["external"]
        external = six.supply(data)
        assert external == sixth["fixtures"]
        assert pair(six.DESK) == sixth["desk"]
        os.link(INDEX[0].resolve(strict=True), data / "press.safetensors")
        print_it(ASK).save(data / "ask.png")
        print_it(PASSAGE).save(data / "passage.png")
        fixture = dict(
            ask=ASK,
            passage=PASSAGE,
            tokens=vocabulary().encode(ASK),
            translate=TRANSLATE,
            book=six.Q,
            absent=six.Q.replace("山", "水"),
        )
        (data / "questions.json").write_text(json.dumps(fixture, ensure_ascii=False))
        actual = pair(EXTRA)
        assert not actual["forbidden"] and actual["invalid"]
        assert actual["camera"] == checks["images"]["passage"]["raw"]
        assert actual["question"] == checks["images"]["question"]["raw"]
        for k in ("prediction", "erased", "diagnostic"):
            assert (
                actual["vectors"][k]
                == checks["masked"]["digests"]["original" if k == "diagnostic" else k]
            )
        for k, name in [
            ("text", "text"),
            ("typed", "text"),
            ("edited", "edited"),
            ("camera", "printed"),
            ("no-index", "printed"),
            ("translation", "translate"),
            ("book-small", "small"),
            ("book-full", "full"),
        ]:
            c = checks[name]["paths"]["typed"] if k.startswith("book") else checks[name]
            r = actual["variants"][k]
            assert (r["answer"], r["original"], r["stop"], r["count"]) == (
                c["ink"],
                c["evidence"],
                c["stop"],
                c["length"],
            )
        assert bindings() == bound
        results = dict(
            plan=PLAN,
            previous=SIXTH,
            earlier=[p for p, _ in prev],
            code=bound,
            identical_builds=2,
            archive=meta,
            unchanged=len(shared),
            added=added,
            legacy_files=opened,
            fixtures=external,
            press=dict(bytes=INDEX[0].stat().st_size, sha256=INDEX[1]),
            interface=interface,
            all_previous_matched=True,
            isolated=actual,
            cost=receipt(cg, start),
        )
        assert not results["cost"]["swap_bytes"] and results["cost"]["seconds"] < 2700
        six.publish(dest / a.name, a.read_bytes())
        assert D(dest / a.name) == meta["sha256"]
        publication = HOME / "isolation.json"
        six.publish(
            publication,
            (
                json.dumps(results, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
            ).encode(),
        )
        print(D(publication), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
