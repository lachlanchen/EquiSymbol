"""A raw image is the only variable input. Seal the geometry, images and readings."""

from __future__ import annotations
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
import torch
from radial import stream_cut_reader as large, stream_open_print as model
from radial.answer_page import encode
from radial.read_lines import materials, PIN
from radial.stream_page_reading import resolve
from radial.stream_unlabelled_reader import CAMERA, CAMERA_SHA
from research import prepare_stream_open_print as src
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write

HERE = "research/emit_stream_open_print.py"
SOURCE = "8d64ffa3f021a55d6f15515701fa861011bea6c03fc3934f9364e78a2ace44e9"
OUT = src.PUB / "freeze.json"
RELEASE = src.HOME / "output"
PICTURES = RELEASE / "pictures.zip"
LEDGER = RELEASE / "emissions.jsonl.gz"
CONDITIONS = {
    "scalar": (0.0, False),
    "half": (0.5, False),
    "hold": (0.90, False),
    "strict": (0.99, False),
    "detect": (0.0, True),
    "union": (0.9, True),
}
DIRECTORY = Path("models/glyph-stream")


def pins():
    assets = {
        CAMERA: CAMERA_SHA,
        DIRECTORY / "flow/boundary.safetensors": PIN,
        model.DIRECTORY / "reader.safetensors": model.WEIGHTS,
        model.DIRECTORY / "regions.safetensors": model.VOTES,
        **materials("print"),
        **{DIRECTORY / "reading/cuts" / k: v for k, v in large.ASSETS.items()},
    }
    assets = {str(k): v for k, v in assets.items()}
    assert __debug__ and all(sha(k) == v for k, v in assets.items())
    files = [HERE, src.HERE, "radial/answer_page.py", "radial/read_lines.py"]
    files.extend(
        "radial/stream_" + n + ".py"
        for n in (
            "cut_reader",
            "scalar_layout",
            "open_print",
            "scalar",
            "reading_layer",
            "unlabelled_reader",
            "optical_words",
            "reading_pixels",
            "page_reading",
            "flow",
            "folio",
            "exchange",
            "tape",
            "ink_sheet",
            "regions",
            "inline",
            "paragraph",
            "capture",
            "vision",
            "print",
            "typebank",
            "selection_base",
        )
    )
    for file in DIRECTORY.glob("*.safetensors"):
        files.append(str(file))
    files += [
        "models/glyph-stream/vision.json",
        "models/glyph-stream/bytes.json",
        "radial/glyph_steady.py",
    ]
    return {k: sha(k) for k in sorted(files)} | assets


def read_page(blob, small, big, store):
    start = perf_counter()
    reader = small.reader
    joint = reader.joint
    data = small.observe(blob)
    observed = perf_counter()
    page = data.capture.folio
    camera = resolve(reader.layout, page, "learned")
    control = large.from_estimates(reader.layout, page, big.read(page))
    compared = perf_counter()
    assert data.estimates.original is page
    raw = dict(
        large=control.mapping.value, camera=camera.mapping.value, scalar_unbroken=data.estimates.text
    )
    original = data.capture
    original.verify()
    archived = {}

    def save(g):
        key = g.fingerprint
        if key not in archived:
            payload = {}
            encode(joint, g, payload, "image")
            tape = payload["image.eqg"]
            h = src.past.digest(tape)
            archived[key] = dict(stream=h, visual=src.past.digest(payload["image.html"]), size=len(g))
            store(h, tape)
        return key

    original_key = save(page)
    answers = {}
    for arm, (threshold, regions) in CONDITIONS.items():
        view = data.view(confidence=threshold, regions=regions)
        surface = view.named(joint)
        assert view.record()["text"] == view.projected
        for j, c in enumerate(view.letters):
            g = view.visual.cells[j]
            if c is None:
                assert surface.cells[j].anonymous() == g.anonymous()
            if view.origins[j] is None:
                assert g.rgba == data.photo.crop(view.boxes[j]).convert("RGBA").tobytes()
            else:
                assert g == page.cells[view.origins[j]]
        answers[arm] = dict(
            visual=save(view.visual),
            reading=save(surface),
            spelling=view.letters,
            origins=view.origins,
            marks=[
                dict(
                    position=j,
                    box=view.boxes[j],
                    glyph=view.visual.cells[j].digest,
                    inserted=view.origins[j] is None,
                )
                for j, c in enumerate(view.letters)
                if c is None
            ],
        )
    return dict(
        projection=answers,
        **raw,
        original=original_key,
        archive=archived,
        meaning=data.estimates.logp,
        turns=int(original.view.orientation.turns),
        skew=float(original.view.deskew),
        bounds=data.bounds,
        plane=original.plane.size,
        cuts=[dict(box=c.box, line=c.line, method=c.method) for c in page.cells],
        proposals=[
            dict(
                index=i,
                bounds=data.combined.boxes[i],
                confidence=data.combined.surface.cells[i].confidence,
            )
            for i in data.combined.positions
        ],
        elapsed=dict(
            shared_camera_scalar_regions=observed - start,
            additional_control=compared - observed,
            carrier=perf_counter() - compared,
        ),
    )


def authenticate(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Provide external emission SHA")
    info = read(OUT)
    assert info["source"] == SOURCE and info["bindings"] == pins()
    assert info["archive"] == sha(PICTURES) and info["outputs"] == sha(LEDGER)
    r = src.roster(SOURCE)
    assert len(r["images"]) == info["n"]
    return info


def rows(pin):
    info = authenticate(pin)
    data = load_rows(LEDGER, info["outputs"])
    for i, (r, (key, b)) in enumerate(zip(data, src.images(SOURCE), strict=True)):
        assert r["id"] == i and r["key"] == key and set(r["projection"]) == set(CONDITIONS)
        yield r, b


@torch.inference_mode()
def main(pin):
    t = perf_counter()
    cg = cpu()
    assert pin == SOURCE and not OUT.exists() and not RELEASE.exists()
    src.roster(pin)
    inputs = pins()
    started = perf_counter()
    small = model.OpenPrint.load(illustrated=True)
    t1 = perf_counter()
    big = large.restore()
    t2 = perf_counter()
    times = dict(small=t1 - started, control=t2 - t1)
    data = []
    written = set()
    with TemporaryDirectory(dir=src.HOME) as temp:
        folder = Path(temp)
        with ZipFile(folder / PICTURES.name, "w") as z:

            def archive(k, b):
                if k not in written:
                    written.add(k)
                    z.writestr(ZipInfo(k), b)

            for i, (k, b) in enumerate(src.images(pin)):
                data.append(dict(id=i, key=k, **read_page(b, small, big, archive)))
                if not i % 20:
                    print(
                        "page",
                        i + 1,
                        "elapsed",
                        round(perf_counter() - t, 3),
                        "streams",
                        len(written),
                        flush=True,
                    )
        with ZipFile(folder / PICTURES.name) as z:
            assert len(z.namelist()) == len(written) and all(
                src.past.digest(z.read(k)) == k for k in written
            )
        output = save_rows(folder / LEDGER.name, data)
        assert len(data) == len(src.roster(pin)["images"]) and inputs == pins()
        folder.rename(RELEASE)
    cost = {
        k: dict(
            median=float(np.median([d["elapsed"][k] for d in data])),
            total=sum(d["elapsed"][k] for d in data),
        )
        for k in data[0]["elapsed"]
    }
    write(
        OUT,
        dict(
            source=pin,
            bindings=inputs,
            n=len(data),
            outputs=output,
            archive=sha(PICTURES),
            streams=len(written),
            restore=times,
            seconds=cost,
            version=torch.__version__,
            cost=receipt(cg, t),
        ),
    )
    print("Output", len(data), sha(OUT), read(OUT)["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
