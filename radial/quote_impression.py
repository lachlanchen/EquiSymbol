"""Select an original sequence of cuts from continuous print on one CPU."""

from __future__ import annotations
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
from io import BytesIO
from base64 import b64encode
import os
import json
import resource
from PIL import Image
from . import stream_impression_reader as runs
from .stream_folio import Folio
from .stream_ink_sheet import sheet, unpack
from .quote_glance_cpu import field


def inventory(camera):
    sensor, _, layout = camera

    def count(model):
        return dict(
            parameters=sum(v.numel() for v in model.parameters()),
            buffers=sum(v.numel() for v in model.buffers()),
            bytes=sum(v.nelement() * v.element_size() for v in model.state_dict().values()),
        )

    return dict(
        optical=count(sensor),
        line_join=count(layout),
        spelling_table=int(sensor.prior.size),
        table_bytes=int(sensor.prior.nbytes),
        selector=runs.fast.PARAMETERS,
    )


def output(answer, packet):
    cells = answer.pictures
    files = {"answer.html": sheet(cells), "location.bin": answer.coordinate}
    assert unpack(files["answer.html"]) == cells
    pictures = list(cells.pages())
    assert Folio.join(pictures) == cells
    for k, value in enumerate(pictures):
        files[f"answer-{k:03d}.png"] = value
    if packet:
        from .stream_exchange import dumps, loads
        from .stream_selection_base import lexicon

        _, joint = lexicon()
        files["answer.eqg"] = dumps(joint.encode(cells))
        assert joint.read(loads(files["answer.eqg"], joint)).cells.strip_labels() == cells
    return files


def photo(path):
    if not path.is_file() or not 0 < path.stat().st_size <= 24 << 20:
        raise ValueError("Supply one printed sheet under 24 MiB")
    blob = path.read_bytes()
    with Image.open(BytesIO(blob)) as im:
        if im.width * im.height > 32_000_000 or getattr(im, "n_frames", 1) != 1:
            raise ValueError("Choose a single still page of up to 32 megapixels")
    return blob


def run(opts):
    import torch
    import cv2

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    start = perf_counter()
    model = runs.Reader.load(opts.fit)
    camera = runs.camera()
    loaded = perf_counter()
    query = field(opts, "question", model.shaper)[0].strip_labels()
    data = photo(opts.image)
    t = perf_counter()
    with torch.inference_mode():
        seen, view, positions = runs.scan(data, *camera)
    camera_end = perf_counter()
    page = runs.prepare(view, model.stamp)
    features = model.measurements(query, page)
    prep_end = perf_counter()
    answer = runs.fast.decode(model.selector.logits(features.view(opts.mode)), page.source)
    finish = perf_counter()
    pixels = output(answer, opts.packet)
    take = positions[answer.start : answer.stop]
    assert seen.folio.take(take).strip_labels() == answer.pictures
    entry = dict(
        model=opts.fit,
        method=opts.mode,
        observations=inventory(camera),
        image=sha256(data).hexdigest(),
        query=query.fingerprint,
        source=page.source.fingerprint,
        original=seen.folio.fingerprint,
        printed=page.reprint.fingerprint,
        proposals=len(seen.folio),
        visible=len(view),
        query_count=len(query),
        start=answer.start,
        stop=answer.stop,
        positions=take,
        boxes=[seen.folio.cells[i].box for i in take],
        coordinate_frame="rectified",
        orientation=seen.view.orientation.turns,
        deskew=seen.view.deskew,
        probability=answer.probability,
        runner_up=answer.alternative,
        pixels=answer.pictures.fingerprint,
        frames=[b64encode(b).decode("ascii") for b in query.pages()] if opts.include_question else None,
        bytes={k: len(b) for k, b in pixels.items()},
        files={k: sha256(b).hexdigest() for k, b in pixels.items()},
        clock=dict(
            load=loaded - start,
            question_and_file=t - loaded,
            scan=camera_end - t,
            features=prep_end - camera_end,
            select=finish - prep_end,
            output=perf_counter() - finish,
        ),
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return pixels, entry


def main(argv=None):
    p = ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--mode", choices=runs.METHODS, default="marginal")
    p.add_argument("--fit", required=True, help="Exact find-shift.json SHA-256")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--packet", action="store_true")
    p.add_argument(
        "--include-question",
        action="store_true",
        help="Store the question as original frames in the private receipt",
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--question")
    for key in ("frame", "sheet", "bytes"):
        group.add_argument("--question-" + key, type=Path)
    args = p.parse_args(argv)
    if os.path.lexists(args.output):
        p.error("Use a new output directory")
    payload, record = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        folder = Path(tmp) / "out"
        folder.mkdir(mode=0o700)
        for path, b in payload.items():
            (folder / path).write_bytes(b)
        (folder / "answer.json").write_text(
            json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        )
        folder.rename(args.output)
    print(json.dumps({k: record[k] for k in ("start", "stop", "pixels")}))


if __name__ == "__main__":
    main()
