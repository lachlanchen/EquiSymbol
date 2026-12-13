"""Compare the portable one-core reader with the research camera on previously selected pages.

Only digests and counts leave the machine. Use the first document in each
selected collection, original and damaged versions, without outcome screening.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import cProfile
import json
import os
import pstats
import statistics
import subprocess
import sys
from zipfile import ZipFile

from radial import read_lines as product
from radial.stream_ink_sheet import unpack
from research import audit_stream_flow as checked
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

grade = checked.grade
out = checked.out
base = grade.base
REPORT = base.PUBLIC / "deployment.json"
HERE = "research/check_stream_page_reading.py"


def arrange(where, variant):
    package = Path("radial")
    discovery = """from radial.read_lines import Reader
from pathlib import Path
import sys
Reader.load(sys.argv[1])
for k,v in sys.modules.items():
    if k=='radial' or k.startswith('radial.'):
        print(Path(v.__file__).resolve().relative_to(Path.cwd()))
"""
    sources = set(
        map(
            Path,
            subprocess.check_output([sys.executable, "-c", discovery, variant], text=True).splitlines(),
        )
    )
    assert package / "read_lines.py" in sources
    root = Path("models/glyph-stream")
    assets = [
        root / k
        for k in (
            "alphabet.json",
            "line.safetensors",
            "layout.safetensors",
            "compass.safetensors",
            "bytes.json",
            "vision.json",
            "flow/boundary.safetensors",
            "tiles/manifest.json",
            "tiles/palette.bin",
            "tiles/fonts-hanazono.LICENSE.txt",
            "tiles/fonts-noto-cjk.LICENSE.txt",
        )
    ]
    assets.append(Path(out.camera.CARD))
    assets.extend(map(Path, product.materials(variant)))
    for path in [*assets, *sources]:
        dst = where / path
        dst.parent.mkdir(exist_ok=True, parents=True)
        os.link(path, dst)
    return dict(
        files={str(k): sha(k) for k in sorted([*assets, *sources])},
        code=sum(p.stat().st_size for p in sources),
        assets=sum(p.stat().st_size for p in assets),
        license_bytes=sum(p.stat().st_size for p in assets if p.suffix == ".txt"),
    )


def cli(where, serial, src, threshold, expected, variant):
    where = where.resolve(strict=True)
    name = where / ("case-" + str(serial))
    photo = where / "page"
    photo.write_bytes(src)
    t = perf_counter()
    log = subprocess.run(
        [
            sys.executable,
            "-m",
            "radial.read_lines",
            str(photo),
            "--camera",
            variant,
            "--output",
            str(name),
            "--method",
            "learned",
            "--confidence",
            str(threshold),
        ],
        stdout=subprocess.PIPE,
        check=True,
        cwd=where,
        env={k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")},
    )
    elapsed = perf_counter() - t
    doc = read(name / "reading.json")
    assert doc["camera"] == variant and doc["camera_materials"] == product.materials(variant)
    assert log.stdout == (doc["text"] + "\n").encode()
    assert all(sha(name / k) == v for k, v in doc["files"].items())
    for field, value in expected.items():
        assert doc[field] == json.loads(json.dumps(value)), field
    return dict(
        whole=elapsed,
        clock=doc["seconds"],
        source=doc["source"],
        threshold=threshold,
        files=doc["files"],
        original=doc["original"],
        reading=doc["language_view"],
    )


def main(freeze, audit, earlier, variant):
    if variant not in product.VARIANTS or not earlier or sha(REPORT) != earlier:
        raise ValueError("Check base reader results")
    report_path = base.PUBLIC / ("deployment-" + variant + ".json")
    start = perf_counter()
    cpu_group = cpu()
    if (
        not __debug__
        or report_path.exists()
        or sha(checked.RECOUNT) != audit
        or read(checked.RECOUNT)["freeze"] != freeze
    ):
        raise ValueError("Require completed original audit")
    manifest, asked, logs = out.verify(freeze)
    assert manifest["weights"] == product.PIN
    tags = {}
    for row in grade.labels(manifest):
        tags.setdefault(row["collection"], row["id"])
    assert set(tags) == set(base.COLLECTIONS)
    selected = list(tags.values())
    t = perf_counter()
    reader = product.Reader.load(variant)
    setup = perf_counter() - t
    rows = []
    cold = []
    metrics = defaultdict(list)
    profile = cProfile.Profile()
    with ZipFile(base.SOURCE / "images.zip") as files, TemporaryDirectory(dir=base.DEVICE) as tmp:
        deploy = arrange(Path(tmp), variant)
        for ordinal, j in enumerate(selected):
            for pos, style in enumerate(("clean", "noisy")):
                n = j * 2 + pos
                page = logs["sources"][n]
                boundary = logs["boundaries"][n + len(asked)]
                assert page["key"] == j and page["style"] == style
                source = files.read(page["photo"])
                assert product.h(source) == page["photo"]
                t = perf_counter()
                camera, answer = reader.read(source, method="learned")
                metrics["reading"].append(perf_counter() - t)
                t = perf_counter()
                packed, card = reader.archive(camera, answer)
                metrics["save_and_check"].append(perf_counter() - t)
                geometry = [r[0] for r in page["layout"]]
                local = [list(g.box) if g.box is not None else None for g in camera.folio.cells]
                record = dict(
                    key=j,
                    style=style,
                    source=card["original"],
                    input=page["photo"],
                    cells=len(local),
                    original_equal=card["original"] == page["source_fp"],
                    boxes_equal=geometry == local,
                    raw_equal=camera.view.text == page["transcript"],
                    reading_equal=card["text"] == boundary["versions"]["learned-line"],
                    address_equal=product.h(packed["original.eqg"]) == page["file"],
                    omitted=len(card["omitted"]),
                    n_image_only=len(card["image_only"]),
                )
                assert unpack(packed["reading.html"]).fingerprint == card["language_view"]
                assert len(card["positions"]) + len(card["omitted"]) == len(camera.folio)
                for i in card["omitted"]:
                    assert camera.folio.cells[i].box is None
                rows.append(record)
                if ordinal == 0:
                    cold.append(cli(Path(tmp), n, source, 0.0, card, variant))
                    if style == "noisy":
                        high = product.resolve(reader.layout, camera.folio, "learned", confidence=1.0)
                        payload, info = reader.archive(camera, high)
                        cold.append(cli(Path(tmp), len(logs["sources"]), source, 1.0, info, variant))
                        original = unpack(payload["reading.html"])
                        for a, i in enumerate(info["positions"]):
                            if i in info["image_only"]:
                                assert original.cells[a].rgba == camera.folio.cells[i].rgba
                        kept = len(info["image_only"])
                        with profile:
                            camera2, second = reader.read(source, method="learned")
                        assert (
                            camera2.folio.fingerprint == camera.folio.fingerprint
                            and second.record() == answer.record()
                        )
                print(
                    j,
                    style,
                    len(local),
                    record["reading_equal"],
                    round(metrics["reading"][-1], 3),
                    flush=True,
                )
    stats = pstats.Stats(profile)
    top = sorted(stats.stats.items(), key=lambda r: -r[1][2])[:12]
    signature = [
        dict(
            module=Path(f[0]).name,
            line=f[1],
            routine=f[2].split(" at 0x")[0],
            exclusive=v[2],
            cumulative=v[3],
        )
        for f, v in top
    ]
    sums = {
        k: sum(x[k] for x in rows)
        for k in rows[0]
        if k.endswith("_equal") or k in ("cells", "omitted", "n_image_only")
    }
    original = read(REPORT)
    assert original["freeze"] == freeze and original["audit"] == audit
    assert [(r["key"], r["input"]) for r in rows] == [(r["key"], r["input"]) for r in original["rows"]]
    report = dict(
        camera=variant,
        earlier=earlier,
        freeze=freeze,
        audit=audit,
        script=sha(HERE),
        package=deploy,
        collections=tags,
        images=len(rows),
        summary=sums,
        rows=rows,
        parameters=dict(
            boundary=sum(t.numel() for t in reader.layout.parameters()),
            camera=sum(t.numel() for t in reader.camera.parameters()),
        ),
        cold=cold,
        strict_image_only=kept,
        profile=signature,
        load=setup,
        warm={k: statistics.median(v) for k, v in metrics.items()},
        times=metrics,
        cost=receipt(cpu_group, start),
    )
    write(report_path, report)
    print(sha(report_path), sums, report["warm"], report["parameters"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
