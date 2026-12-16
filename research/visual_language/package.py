"""Build, reinstall and exercise the complete compact visual model on one CPU.

The package includes a code and weight manifest and can be installed offline.
No training rows or evaluation responses are part of the release.
"""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
from zipfile import ZipFile

import build_ilm as wheel
from research import check_ink_wheel as old
from research.emit_stream_inline import cpu, receipt
from research.glyph_law.student import decision as training
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read, write
from research.visual_reading import emit, replay
from . import cache, measure, parity, probe

VERSION = "0.10.0"
MODULES = [
    "answering",
    "answer_prediction",
    "anchor_reader",
    "visual_anchors",
    "pooled_reader",
    "context_reader",
    "visual_language",
    "glyph_projection",
    "ilm",
    "visual_features",
    "visual_cache",
    "visual_moments",
    "visual_runs",
    "uncertain_page",
]
SIZES = {"local": 20_732_233, "joint": 21_156_826}
OUT = cache.PUBLIC / "deployment.json"


def pin(result, proof):
    bindings = proof["bindings"]
    b = bindings["binding"]
    delivery = result["delivery"]
    if (
        set(delivery) != {"default_camera", "reuse"}
        or set(delivery["reuse"]) != set(SIZES)
        or delivery["default_camera"] not in SIZES
    ):
        raise ValueError("Two camera settings required")
    assert all(isinstance(v, bool) for v in delivery["reuse"].values())
    spec = dict(
        format="equisymbol/visual/1",
        **delivery,
        parameters=SIZES,
        weights=dict(
            reader=b["reader"],
            writer=b["writer"],
            local=b["cameras"]["local"],
            joint=b["cameras"]["joint"],
            optical=bindings["weights"],
        ),
    )
    reader, writer = emit.model_files()
    assets = {
        "reader.safetensors": reader,
        "writer.safetensors": writer,
        "joint.safetensors": emit.fit.paths("joint")[1],
        "optical.bin": cache.PATH,
    }
    if sha(emit.PREDICT[0]) != spec["weights"]["local"] or any(
        sha(p) != spec["weights"][Path(name).stem] for name, p in assets.items()
    ):
        raise ValueError("Wrong release assets")
    return spec, assets


def payload(spec, assets):
    body = wheel.collect()
    body[wheel.PACKAGE + "visual_runs.cpp"] = wheel.read("equisymbol/visual_runs.cpp")
    parent = wheel.PACKAGE + str(wheel.EYE / "visual") + "/"
    model = wheel.encode(spec)
    for name, p in assets.items():
        raw = wheel.read(p)
        if sha256(raw).hexdigest() != spec["weights"][Path(name).stem]:
            raise ValueError("Asset drift")
        body[parent + name] = raw
    body[parent + "model.json"] = model
    body[parent + "model.sha256"] = sha256(model).hexdigest().encode("ascii") + b"\n"
    manifest = wheel.PACKAGE + "manifest.json"
    body.pop(manifest)
    body[manifest] = wheel.encode(
        {
            k.removeprefix(wheel.PACKAGE): dict(bytes=len(v), sha256=sha256(v).hexdigest())
            for k, v in body.items()
        }
    )
    return body


@contextmanager
def target():
    # Preserve the prior wheel and its audit. Only this release needs Torch as a
    # non-optional dependency for every full language call.
    key = wheel.NAME + "-" + VERSION
    original = wheel.metadata

    def metadata():
        head = original()
        return head.replace(
            b"""Requires-Dist: torch>=2.6,<3; extra == "learn"\n""", b"Requires-Dist: torch>=2.6,<3\n"
        )

    with patch.multiple(
        wheel,
        ENTRY=wheel.ENTRY + tuple(MODULES),
        VERSION=VERSION,
        RELEASE=key,
        INFO=key + ".dist-info/",
        FILENAME=key + "-" + wheel.TAG + ".whl",
        metadata=metadata,
    ):
        assert len(wheel.ENTRY) == len(set(wheel.ENTRY))
        assert b"Requires-Dist: torch>=2.6,<3\n" in wheel.metadata()
        yield


def install(root, spec, assets):
    paths = []
    with target():
        for part in ("first", "second"):
            content = payload(spec, assets)
            with patch.object(wheel, "collect", return_value=content):
                folder = root / part
                paths.append(folder / wheel.build_wheel(folder))
            del content
        path = paths[0]
        assert sha(path) == sha(paths[1])
        folder = root / "package"
        _, duration = old.invoke(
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
                str(path),
            ],
            root,
        )
        report = old.audit(path, folder)
        report.update(
            reproducible=True,
            install_seconds=duration,
            model=sha(folder / wheel.PACKAGE / wheel.EYE / "visual/model.json"),
        )
        return report, path


def translation(root, source):
    task = "translations"
    w = emit.writers
    p = w.engine.PUBLIC / task / "result.json"
    if sha(p) != source:
        raise ValueError("Bind the existing translation comparison")
    prompts, reports = w.check(task, read(p)["source"])
    row = next(iter(load_rows(w.raw(task, "guided", task), reports["guided"]["outputs"][task]["file"])))
    queries = prompts[task]
    assert row["id"] == queries[0]["id"]
    files = old.inputs(root, queries)
    a = w.external.record.read(w.external.page(queries[0]).page, row["reply"])
    return files, dict(visible=a.cells.fingerprint, stop=a.stop, n=len(a.cells))


def pack_reading(root, proof):
    study = measure.STUDY
    _, docs, photos = emit.enrollment(study)
    original = measure.base.closed(measure.ORIGINAL, proof["bindings"]["original"])
    ref = {
        False: replay.native_rows(measure.ORIGINAL, original, docs, photos),
        True: replay.native_rows(study, proof, docs, photos),
    }
    expected = {c + ("-table" if u else "-original"): [] for c in SIZES for u in (False, True)}
    selected = set()
    cases = []
    with ZipFile(study.archive / "pages.zip") as z:
        for d, photo in zip(docs, photos, strict=True):
            if d["key"] in selected:
                continue
            selected.add(d["key"])
            for mode in study.views:
                p = photo[mode]
                raw = z.read(p)
                assert sha256(raw).hexdigest() == p
                (root / p).write_bytes(raw)
                for j, q in enumerate(d["questions"]):
                    cases.append(dict(question=q, picture=p))
                    for u, items in ref.items():
                        for c in SIZES:
                            (out,) = [
                                a["reply"]
                                for a in items[d["id"]]
                                if a["camera"] == c
                                and a["condition"] == "aligned"
                                and a["format"] == mode
                                and a["slot"] == j
                            ]
                            fields = (
                                "error",
                                "left",
                                "right",
                                "visible",
                                "observed",
                                "spelling",
                                "holes",
                            )
                            expected[c + ("-table" if u else "-original")].append(
                                {k: out[k] for k in fields if k in out}
                            )
    assert len(cases) == 16 and len(selected) == 4
    write(root / "cases.json", cases)
    return cases, expected


def compare(records, expected, signal, spec):
    tested = {}
    assert set(records) == set(expected)
    for id, row in records.items():
        camera = id.split("-")[0]
        check = row["inventory"]
        assert (
            check["total"] == spec["parameters"][camera]
            and check["camera_file"] == spec["weights"][camera]
        )
        assert (
            check["reader_weights"] == spec["weights"]["reader"]
            and check["writer_weights"] == spec["weights"]["writer"]
        )
        if id.endswith("-table"):
            assert check["optical_table"] == spec["weights"]["optical"]
        a, b = row["reading"], expected[id]
        assert row["writing_inputs"] == 3 and len(a) == len(b) == 16
        tested[id] = dict(
            gpu_reading_equal=sum(x == y for x, y in zip(a, b, strict=True)),
            reading_n=len(a),
            gpu_writer_equal=row["writing"] == signal,
            camera_failures=sum(x["error"] is not None for x in a),
            inventory=check,
            seconds=row["seconds"],
            maxrss_kib=row["maxrss_kib"],
            answer=probe.stamp(a),
            writing=row["writing"],
        )
    checks = {}
    for camera in SIZES:
        a, b = records[camera + "-original"], records[camera + "-table"]
        equal = {f: a[f] == b[f] for f in ("reading", "writing", "hidden", "filled", "mark")}
        assert a["inventory"]["learned_bytes"] == b["inventory"]["learned_bytes"]
        checks[camera] = equal
        if spec["reuse"][camera] and not all(equal.values()):
            raise ValueError("CPU lookup changed a selected response")
    return tested, checks


def command(root, name, args):
    raw, time = old.invoke(
        [
            "-c",
            old.BOOT + 'runpy.run_module("equisymbol.ilm",run_name="__main__")',
            *args,
            "--output",
            name,
        ],
        root,
    )
    doc = json.loads(raw)
    folder = root / name
    assert doc == read(folder / "result.json")
    for file, digest in doc["files"].items():
        assert sha(folder / file) == digest
    return doc, dict(seconds=time, response=probe.stamp(doc), n=len(doc["files"]), status=doc["status"])


def recover(root, spec, reference, docs):
    z = next(i for i, x in enumerate(reference["reading"]) if x["error"] is None)
    d, req = reference["reading"][z], docs[z]
    results = {}
    readback, results["read"] = command(
        root, "reading", ["read", "--source-image", req["picture"], "--question", req["question"]]
    )
    assert (
        readback["answer"]["sha256"] == d["visible"] and readback["evidence"]["sha256"] == d["observed"]
    )
    assert readback["exact_display"]["text"] == d["spelling"]
    writeback, results["write"] = command(
        root, "writing", ["write", "--question-ink", "q.html", "--maximum", "192"]
    )
    assert (
        writeback["answer"]["sha256"] == reference["writing"]["visible"]
        and writeback["stop"] == reference["writing"]["stop"]
    )
    restored, results["complete"] = command(
        root, "cover", ["complete", "--source-mark", "mark.png", "--source-ink", "q.html", "--hide", "1"]
    )
    assert (
        restored["filled"]["sha256"] == reference["filled"]
        and restored["answer"]["sha256"] == reference["hidden"]
    )
    second, results["reentry"] = command(
        root,
        "reenter",
        ["complete", "--source-ink", "cover/filled.html", "--hide", "1", "--pictures-only"],
    )
    assert second["filled"] == restored["filled"] and second["answer"] == restored["answer"]
    assert "hypothesis" not in second and spec["default_camera"] == second["model"]["camera_mode"]
    return results


def main(seal, writing):
    t = perf_counter()
    cg = cpu()
    if not __debug__ or sha(parity.OUT) != seal or sha(training.RESULT) != writing:
        raise ValueError("Supply the independent reading and writing decisions")
    if OUT.exists():
        raise FileExistsError(OUT)
    item = read(parity.OUT)
    assert item["code"] == sha(parity.__file__)
    proof = measure.frozen(item["freeze"])
    base = parity.before(item["baseline"], proof["bindings"]["original"])
    spec, assets = pin(item, proof)
    assert spec["default_camera"] == ("joint" if base["decision"]["robustness"] else "local")
    assert spec["reuse"] == {k: v["accepted"] for k, v in item["speed"].items()}
    tr = read(training.RESULT)
    assert tr["training"]["guided"]["source"] == spec["weights"]["writer"]
    with TemporaryDirectory() as p:
        root = Path(p)
        build, path = install(root, spec, assets)
        print("packaged", build["archive"], flush=True)
        q, answer = translation(root, tr["translations"])
        docs, expected = pack_reading(root, proof)
        shutil.copyfile(probe.__file__, root / "probe.py")
        raw, wall = old.invoke(
            ["-c", old.BOOT + 'runpy.run_path("probe.py",run_name="__main__")', str(Path.cwd())], root
        )
        result = json.loads(raw)
        assert result["hash"] == probe.stamp(docs)
        records = result.pop("runs")
        tested, checks = compare(records, expected, answer, spec)
        camera = spec["default_camera"]
        default = records[camera + ("-table" if spec["reuse"][camera] else "-original")]
        commands = recover(root, spec, default, docs)
        dest = cache.PRIVATE / build["filename"]
        if dest.exists() and sha(dest) != build["digest"]:
            raise FileExistsError(dest)
        if not dest.exists():
            shutil.copyfile(path, dest)
        assert sha(dest) == build["digest"]
    cost = receipt(cg, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 1800
    report = dict(
        reading=seal,
        writing=writing,
        build=build,
        model=spec,
        inputs=q,
        code={
            str(Path(x).resolve().relative_to(Path.cwd())): sha(x)
            for x in (__file__, probe.__file__, old.__file__, wheel.__file__)
        },
        expected_translation=answer,
        comparison=tested,
        parity=checks,
        cli=commands,
        offline=dict(**result, isolated_wall=wall),
        cost=cost,
    )
    write(OUT, report)
    print("installed", spec["default_camera"], checks, build["digest"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
