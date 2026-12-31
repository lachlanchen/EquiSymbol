"""Add ordered shape evidence to the existing visual reader on request."""

from __future__ import annotations

import argparse
import asyncio
import gc
import socket
from time import perf_counter
import sys

from aiohttp import web

from . import visual, workbook
from .desk import check

# A closed set of inference parameters. No source roster or expected answers.
ANSWER = "6fb94499dea0ce542282d7e88202a8c0968f8b2077e29da9ba696fa3ddf414a3"
CAMERA = {
    "arm": "hands",
    "grid": "84867a53064acd6a27704a5a2a05192cd351c849eec5ab8f9d0fe535bf17f775",
    "network": "6a0b3d8481ff70a9ccd0be298172377ca1d385bd04ca579862f6d19386ec7139",
}
PAIRS = "83a7e7726188079f2bea52d23d6003834c3f1b098e3ff1f43c330c78e993e3b3"
VERIFIED = "b39c09be5d7887aa61445df957e8329ec8419638c515b3af49e0ca1257f0c7f1"
KEY = "styles"
OPTION = dict(
    title="Chinese · Printed styles",
    title_zh="中文 · 多种印刷字体",
    previous=True,
    research=True,
    pin=VERIFIED,
    purpose="Read horizontal text with clues from neighbouring marks. Most questions on calligraphic styles failed. Compare each answer with the original.",
    purpose_zh="结合相邻字形阅读横排文字。书法字体上的问题大多答错，请逐字核对原图。",
)


def load():
    """Restore exactly the weights used by Forward, including the CPU camera."""
    from .. import handwriting_page, paper_reader, stream_camera
    from ..chain_camera import Camera
    from ..reading_chain import Links

    if paper_reader.ROOT != ANSWER:
        raise ValueError("The visual answer model has changed.")
    graph = handwriting_page.WEIGHTS.parent / "reading-chain" / "transitions.npz"
    links = Links.load(graph, PAIRS, 8192)
    sensor = Camera(handwriting_page.camera(CAMERA), links)
    return stream_camera.Reader.load(sensor=sensor, device="cpu", graphs=False)


class Desk(workbook.Desk):
    """Share the original ink and history interface. Only one reader stays in RAM."""

    def about(self):
        meta = super().about()
        lens = meta["lens"]
        lens["readers"] = {**lens["readers"], KEY: OPTION.copy()}
        return meta

    def load(self, key):
        if key != KEY:
            return super().load(key)
        if self.key == KEY and self.engine is not None:
            return False
        self.engine = None
        self.key = None
        gc.collect()
        self.engine = load()
        self.key = key
        return True

    def answer(self, row, pulse=None, cancel=None):
        if (
            not isinstance(row, dict)
            or row.get("reader") != KEY
            or row.get("mode") != "lens"
        ):
            return super().answer(row, pulse, cancel)
        import torch

        with self.lock, torch.inference_mode():
            start = perf_counter()
            check(cancel)
            # Both cameras accept the same packets and visual history.
            (fmt, page), (channel, q), previous = workbook.inputs(
                dict(row, reader="printed")
            )
            if self.key != KEY and pulse:
                pulse("restore")
            before = perf_counter()
            cold = self.load(KEY)
            ready = perf_counter()
            check(cancel)
            if pulse:
                pulse("read")
            fields = workbook.Record()
            result = workbook.strip_answer(
                "printed", self.engine, page, q, previous, fields, cancel
            )
            check(cancel)
            end = perf_counter()
            return dict(
                native=True,
                reader=KEY,
                release=VERIFIED,
                input=fmt,
                question_input=channel,
                offered_previous=previous is not None,
                restore_s=ready - before if cold else 0.0,
                warm_s=end - ready,
                seconds=end - start,
                strips=fields.strips,
                blobs=fields.blobs,
                **result,
            )


async def serve(desk, args):
    with socket.socket() as s:
        s.settimeout(0.2)
        if not s.connect_ex((visual.HOST, args.port)):
            raise RuntimeError(
                "Another desk is open. Close it before starting this one."
            )
    app = web.AppRunner(
        visual.application(desk, args.port),
        access_log=None,
        auto_decompress=False,
        shutdown_timeout=15,
    )
    await app.setup()
    try:
        await web.TCPSite(app, visual.HOST, args.port).start()
        print(
            "EquiSymbol · Visual reader with printed styles. Press Ctrl+C to close.",
            flush=True,
        )
        visual.boot.show(args.port, not args.no_browser)
        await asyncio.Event().wait()
    finally:
        await app.cleanup()


def main():
    parser = argparse.ArgumentParser(
        description="Open the CPU visual reader with an additional Chinese print camera."
    )
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Restore and verify the added reader, then exit.",
    )
    parser.add_argument("--port", type=int, default=visual.PORT)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a local port between 1024 and 65535.")
    import torch

    torch.set_num_threads(1)
    try:
        desk = Desk()
        if args.check:
            desk.load(KEY)
            print(KEY, VERIFIED, flush=True)
        else:
            asyncio.run(serve(desk, args))
    except KeyboardInterrupt:
        return 0
    except (ValueError, RuntimeError, OSError) as e:
        print(str(e), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
