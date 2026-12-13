"""Compare the shipped print-only model against every complete research page.

Images enter both encoders privately. Hashes bind the printed source, the
sequence of original glyph cells and a separately re-encoded reading.
"""

from __future__ import annotations
from collections import Counter, defaultdict
from time import perf_counter
from pathlib import Path
import json
import statistics
import sys
from zipfile import ZipFile

import cv2
import torch
from radial import read_lines as product
from research import check_stream_page_reading as bench
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

FIRST = bench.base.PUBLIC / "deployment-print.json"
FINAL = bench.base.PUBLIC / "print-replay.json"


def validate(pin):
    if not pin or sha(FIRST) != pin:
        raise ValueError("Check print deployment")
    deploy = read(FIRST)
    files = deploy["package"]["files"]
    if deploy["camera"] != "print" or not all(sha(Path(k)) == v for k, v in files.items()):
        raise ValueError("Different shipped reader")
    recount = bench.checked.RECOUNT
    if sha(recount) != deploy["audit"] or read(recount)["freeze"] != deploy["freeze"]:
        raise ValueError("Unmatched page study")
    return deploy


def compare(camera, answer, packed, report, page, boundary):
    assert boundary["photo"] == page["photo"]
    assert len(report["positions"]) + len(report["omitted"]) == len(camera.folio)
    assert len(instant := report["characters"]) == len(report["positions"])
    assert [r["box"] for r in json.loads(json.dumps(report["rectangles"]))] == [
        list(g.box) if g.box else None for g in camera.folio.cells
    ]
    for i in report["omitted"]:
        g = camera.folio.cells[i]
        assert g.box is None and g.method == "layout" and g.text == "\n"
    return dict(
        original=report["original"] == page["source_fp"],
        bytecode=product.h(packed["original.eqg"]) == page["file"],
        boxes=[list(g.box) if g.box else None for g in camera.folio.cells]
        == [a[0] for a in page["layout"]],
        camera=camera.view.text == page["transcript"] == report["latent"],
        decisions=json.loads(json.dumps(report["signals"])) == boundary["decisions"],
        reading=answer.mapping.value == report["text"] == boundary["versions"]["learned-line"],
        address=all(instant[k] == report["text"][k] for k in range(len(instant))),
    )


@torch.inference_mode()
def main(pin):
    if not __debug__ or FINAL.exists():
        raise ValueError("Check release")
    start = perf_counter()
    root = cpu()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    deploy = validate(pin)
    _, asked, logs = bench.out.verify(deploy["freeze"])
    model = product.Reader.load("print")
    all_pages = logs["sources"]
    boundaries = logs["boundaries"][len(asked) :]
    items = []
    totals = Counter()
    clocks = defaultdict(list)
    with ZipFile(bench.base.SOURCE / "images.zip") as pictures:
        for i, (p, b) in enumerate(zip(all_pages, boundaries, strict=True)):
            source = pictures.read(p["photo"])
            assert product.h(source) == p["photo"]
            t = perf_counter()
            camera, answer = model.read(source, method="learned")
            saved = perf_counter()
            packed, report = model.archive(camera, answer)
            done = perf_counter()
            checks = compare(camera, answer, packed, report, p, b)
            times = dict(read=saved - t, archive=done - saved)
            for k, v in times.items():
                clocks[k].append(v)
            totals.update({k: int(ok) for k, ok in checks.items()})
            totals.update(
                pages=1,
                original_cells=len(camera.folio),
                rectangles=sum(g.box is not None for g in camera.folio.cells),
                reading_cells=len(report["characters"]),
                omitted=len(report["omitted"]),
                image_only=len(report["image_only"]),
            )
            items.append(
                dict(
                    page=i,
                    source=p["photo"],
                    checks=checks,
                    original=report["original"],
                    language_view=report["language_view"],
                    sizes={k: len(data) for k, data in packed.items()},
                    files=report["files"],
                    seconds=times,
                )
            )
            if (i + 1) % 50 == 0:
                print(i + 1, dict(totals), flush=True)
    assert len(items) == len(all_pages) and validate(pin) == deploy
    seconds = {
        k: dict(total=sum(a), median=statistics.median(a), p95=sorted(a)[int(0.95 * len(a))])
        for k, a in clocks.items()
    }
    write(
        FINAL,
        dict(
            script=sha(__file__),
            deployment=pin,
            freeze=deploy["freeze"],
            totals=dict(totals),
            clock=seconds,
            cost=receipt(root, start),
            items=items,
        ),
    )
    print(sha(FINAL), dict(totals), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
