"""Read with the fitted normalisation vectors, using one unmerged checkpoint.

Only the twenty internal gain vectors change. Use --sight to print the
question, or pass physical glyphs directly. A page is optional.
"""

from contextlib import contextmanager
from pathlib import Path
import sys
import json
from time import perf_counter
import torch

from . import sightline, sightline_model as app
from .visual_dialogue import reading_gain as g


@contextmanager
def adapted(base, pin, origin):
    """Own the backbone exclusively until all answers have been written."""
    if base.about.get("adapter_sha256") is not None or base.about.get("arm") not in (
        None,
        "original",
    ):
        raise ValueError("Start from the original backbone")
    values = g.read(digest=pin)
    info = dict(base.about)
    count = dict(info["components"], location=0, adaptation=0)
    info.update(
        model="sightline",
        arm="gain",
        adapter_sha256=pin,
        gain_origin_sha256=origin,
        spatial=None,
        components=count,
        parameters=sum(count.values()),
        replaced_parameters=g.COUNT,
        backbone=base.about["source"],
        source=base.about["source"] + " with fitted internal gains (research)",
    )
    with g.install(base.net.model, values, origin=origin):
        reader = app.Reader(base.net, base.proc, info, eye=base.camera.eye)
        reader.lock = base.lock
        yield reader


@contextmanager
def opened(device="0", folder=None):
    from .gain_release import SHA256, ORIGIN

    with sightline.opened(device, folder) as base, adapted(base, SHA256, ORIGIN) as r:
        yield r


def arguments(argv=None):
    args = app.arguments(argv)
    if args.arm != "original" or args.drawings or args.view in app.APPROVED:
        raise ValueError(
            "Use the gain model alone, without another update or view policy"
        )
    return args


def main(argv=None):
    args = arguments(argv)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    t = perf_counter()
    with opened(args.device, args.folder) as r:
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
