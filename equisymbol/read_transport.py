"""Use the ordinary visual reader with the small output map at every writing step.

Use --map odds or --map state before the ordinary sightline-model options.
--sight prints the question. Without a source image the model can still
answer ordinary requests. A server or CLI process owns a full model session.
"""

from contextlib import contextmanager
from pathlib import Path
import argparse
import sys
import json
from time import perf_counter
import torch

from . import sightline, sightline_model as app
from .visual_dialogue.ink_transport import Transport, SIZE, FITS

FOLDER = Path("models/glyph-stream/ink-transport")


def released():
    try:
        from .transport_weights import WEIGHTS
    except ImportError as missing:
        raise FileNotFoundError(
            "Install the published transport weights and their digests"
        ) from missing
    if set(WEIGHTS) != set(FITS) or len(set(WEIGHTS.values())) != 2:
        raise ValueError("Invalid transport manifest")
    return dict(WEIGHTS)


@contextmanager
def adapted(base, arm, weights):
    """For an exclusively owned backbone. Close the reader before changing maps."""
    if arm not in FITS or base.about.get("adapter_sha256") is not None:
        raise ValueError("This requires a clean visual backbone")
    pin = weights[arm]
    delta = Transport.read(FOLDER / (arm + ".safetensors"), pin, base.net.device)
    info = dict(base.about)
    count = dict(info["components"], adaptation=SIZE)
    info.update(
        model="sightline",
        arm=arm,
        adapter_sha256=pin,
        spatial=None,
        components=count,
        parameters=sum(count.values()),
        backbone=base.about["source"],
        source=base.about["source"] + " + " + arm + " transport (research)",
    )
    with delta.enable(base.net):
        reader = app.Reader(base.net, base.proc, info, eye=base.camera.eye)
        reader.lock = base.lock
        yield reader


@contextmanager
def opened(device="0", folder=None, *, arm="odds"):
    pins = released()
    if arm not in FITS:
        raise ValueError("Select odds or state")
    with sightline.opened(device, folder) as base, adapted(base, arm, pins) as r:
        yield r


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, add_help=False)
    p.add_argument("--map", choices=FITS, default="odds", dest="fit")
    options, extra = p.parse_known_args(argv)
    if any(k in extra for k in ("-h", "--help")):
        p.print_help()
    args = app.arguments(extra)
    if args.arm != "original" or args.drawings or args.view in app.APPROVED:
        p.error("Use a single --map without an adaptation, field or illustrated lookup")
    return options.fit, args


def main(argv=None):
    arm, args = arguments(argv)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    t = perf_counter()
    with opened(args.device, args.folder, arm=arm) as r:
        if args.serve:
            with app.browser(r, args) as room:
                print(f"http://127.0.0.1:{room.server_port}/", flush=True)
                try:
                    room.serve_forever()
                except KeyboardInterrupt:
                    pass
            return
        ready = perf_counter()
        output = app.invoke(r, args)
        record = output.save(args.out)
        print(
            json.dumps(
                dict(
                    model=r.about,
                    text=record.get("option_text", record.get("text")),
                    stop=record.get("stop"),
                    index=record.get("index"),
                    response_and_save_s=perf_counter() - ready,
                    load_s=ready - t,
                    glyphs=str(Path(args.out) / "answer.eqg"),
                    image=str(Path(args.out) / "answer.png"),
                ),
                ensure_ascii=False,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main(sys.argv[1:])
