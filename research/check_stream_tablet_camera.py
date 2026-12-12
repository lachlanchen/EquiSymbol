"""Verify deployed tablet dispatch and visual answers on the original 30 photographs."""

from time import perf_counter
from zipfile import ZipFile
from pathlib import Path
import numpy as np
from collections import Counter
from radial.stream_folio import Folio, Glyph
from research.emit_stream_material import LOCAL
from research.stream_exam_kit import save_rows
from research.stream_localization import pairing, overlap

from radial.stream_tablet_camera import Tablet, QUALIFIED, CLASSIFICATION
from research.emit_stream_clay_order import pictures, PIN, FREEZE, STREAM, MODES, recover, array
from research.emit_stream_material import ROWS, FREEZE as ROUTES, PUBLIC
from research.stream_exam_kit import load_rows
from research.stream_rubbings import cpu, receipt, verify, write, sha


RECORDS = LOCAL / "cpu.jsonl.gz"


def run(freeze):
    cg = cpu()
    start = perf_counter()
    destination = PUBLIC / "replay.json"
    if destination.exists():
        raise FileExistsError("Already checked")
    fit = verify(FREEZE, freeze)
    assert sha(STREAM) == fit["sha256"] and fit["modes"] == list(MODES)
    gate = verify(PUBLIC / "result.json", QUALIFIED)
    expected = [
        r for r in load_rows(ROWS, verify(ROUTES, gate["freeze"])["rows"]) if r["group"] == "tablet"
    ]
    camera = Tablet.load()
    loaded = perf_counter() - start
    addresses = 0
    pixels = 0
    count = 0
    measured = []
    moved = []
    parity = Counter()
    records = []
    with ZipFile(STREAM) as z:
        for i, ((key, im), prior) in enumerate(zip(pictures("test", PIN), expected, strict=True)):
            assert key == prior["key"]
            t = perf_counter()
            seen = camera.inspect(im)
            measured.append(perf_counter() - t)
            assert bool(seen) == prior["route"]
            if not seen:
                records.append(dict(key=key, locations=[], classes=[]))
                continue
            _, folio = seen
            start_read = perf_counter()
            signs = camera.signs(folio)
            moved.append(perf_counter() - start_read)
            stem = f"{i}/"
            n = array(z, stem + "frames.npy")
            original = recover(z, stem + "photo/", n[0])
            exemplar = recover(z, stem + "context/", n[1 + MODES.index("context")])
            coords = array(z, stem + "positions.npy")
            cells = Folio(
                tuple(
                    Glyph.from_image(
                        im.crop(tuple(map(int, xy[:4]))), box=tuple(map(int, xy[:4])), line=int(xy[4])
                    )
                    for xy in coords
                )
            )
            assert original.fingerprint == cells.fingerprint and signs.original == folio
            old = camera.signs(cells)
            assert old.examples == exemplar and old.packet == z.read(stem + "context/labels.bin")
            records.append(
                dict(
                    key=key,
                    locations=[[*g.box, g.line, g.confidence] for g in folio.cells],
                    classes=signs.classes,
                )
            )
            parity["input_frames"] += int(original.fingerprint == folio.fingerprint)
            parity["output_frames"] += int(signs.examples == exemplar)
            parity["old_count"] += len(cells)
            parity["new_count"] += len(folio)
            iou = overlap([c.box for c in cells.cells], [c.box for c in folio.cells])
            links = pairing(iou, at=0.5)
            parity["linked"] += len(links[0])
            for a, b in zip(*links, strict=True):
                parity["same_location"] += int(cells.cells[a].box == folio.cells[b].box)
                parity["same_class"] += int(old.classes[a] == signs.classes[b])
                parity["same_location_and_class"] += int(
                    cells.cells[a].box == folio.cells[b].box and old.classes[a] == signs.classes[b]
                )
            pixels += sum(g.width * g.height for g in original.cells)
            addresses += len(folio)
            count += 1
            print(i, count, addresses, round(perf_counter() - start, 2), flush=True)
    assert len(measured) == 30 and count == gate["groups"]["tablet"]["routed"]
    write(
        destination,
        dict(
            gate=QUALIFIED,
            classification=CLASSIFICATION,
            archive=freeze,
            slots=addresses,
            original_location_replays=parity["old_count"],
            cpu_parity=dict(parity),
            decisions=save_rows(RECORDS, records),
            superseded_check=dict(
                sha="13df70bf57a96511fa45b1a6568adedd0f52deacc6cef9a7565030d49dfef89a",
                stopped="first differing location frame",
                result="failed",
            ),
            returned=count,
            photos=len(measured),
            pixels=pixels,
            median_seconds=dict(locate=float(np.median(measured)), recognize=float(np.median(moved))),
            restore=loaded,
            code={
                str(p): sha(p)
                for p in [
                    "radial/stream_tablet_camera.py",
                    "radial/stream_material.py",
                    "radial/stream_locator.py",
                    "radial/stream_clay_context.py",
                    str(Path(__file__).relative_to(Path.cwd())),
                ]
            },
            resources=receipt(cg, start),
        ),
    )
    print(sha(destination))


if __name__ == "__main__":
    import sys

    run(*sys.argv[1:])
