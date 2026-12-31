"""Read an initial page, then ask about the reply using its original strokes."""

from __future__ import annotations

import argparse
import asyncio
import gc
import os
import sys
from time import perf_counter

from aiohttp import web

from . import questions, visual, workbook
from .desk import check
from .unified_answers import Unified
from .workbook_models import HOME

KEY = "linked"
METHOD = "third_preserve"
INDEX = HOME / "retained-actions/third_preserve.json"
PIN = "813dd931c17c83dd7f0bb12226b44534b89bc7ef57f1478b3e4dee381bbc211a"
VERIFIED = "7081f54279557ca3035113acb7ae339060433da9a944b7bad3d03263b4dcfa76"
OPTION = dict(
    title="English · Carry an answer to a second page",
    title_zh="英文 · 用原字形跨页追问",
    can_decline=True,
    previous=False,
    pin=PIN,
    verification=VERIFIED,
    research=True,
    purpose="Read the first page, insert its answer into a new question and switch pages. Check both replies. The reader needs the passages and the intermediate question.",
    purpose_zh="逐题阅读，将第一题的回答插入下一题，换页再问。测试使用已选好的原文。请核对两次引用。",
)


class Desk(questions.Desk):
    """One resident model. Changing the reader frees its predecessor before restore."""

    def about(self):
        info = super().about()
        lens = info["lens"]
        lens["readers"] = {KEY: OPTION.copy(), **lens["readers"]}
        lens["default"] = KEY
        return info

    def load(self, key):
        if key != KEY:
            return super().load(key)
        if self.key == key and self.engine is not None:
            return False
        self.key = self.engine = None
        gc.collect()
        self.engine = Unified(INDEX, PIN)
        self.key = key
        return True

    def answer(self, row, pulse=None, cancel=None):
        if (
            not isinstance(row, dict)
            or row.get("mode") != "lens"
            or row.get("reader") != KEY
        ):
            return super().answer(row, pulse, cancel)
        import torch

        with self.lock, torch.inference_mode():
            start = perf_counter()
            check(cancel)
            # Reuse the earlier reader's two-field parser, including history rejection.
            (fmt, page), (channel, question), _ = workbook.inputs(
                dict(row, reader="unified")
            )
            if self.key != KEY and pulse:
                pulse("restore")
            before = perf_counter()
            cold = self.load(KEY)
            ready = perf_counter()
            check(cancel)
            if pulse:
                pulse("read")
            record = workbook.Record()
            result = self.engine.respond(page, question, record, cancel)
            check(cancel)
            end = perf_counter()
            return dict(
                native=True,
                reader=KEY,
                release=PIN,
                input=fmt,
                question_input=channel,
                offered_previous=False,
                restore_s=ready - before if cold else 0.0,
                warm_s=end - ready,
                seconds=end - start,
                strips=record.strips,
                blobs=record.blobs,
                **result,
            )


async def serve(port, show):
    app = questions.application(Desk(), port)
    runner = web.AppRunner(
        app, access_log=None, auto_decompress=False, shutdown_timeout=15
    )
    await runner.setup()
    try:
        await web.TCPSite(runner, visual.HOST, port).start()
        print(
            "EquiSymbol · Carry an answer to the next page. Press Ctrl+C to close.",
            flush=True,
        )
        visual.boot.show(port, show)
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


def main():
    p = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Read two supplied pages. Insert a printed reply into a new question on the next page.",
    )
    p.add_argument("--port", type=int, default=visual.PORT)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument(
        "--check",
        action="store_true",
        help="Restore the two-page reader on the CPU and exit.",
    )
    args = p.parse_args()
    if not 1024 <= args.port <= 65535:
        p.error("Choose a local port between 1024 and 65535.")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch

    torch.set_num_threads(1)
    try:
        if args.check:
            desk = Desk()
            questions.assets()
            desk.load(KEY)
            print(KEY, METHOD, desk.about()["lens"]["readers"][KEY]["pin"])
        else:
            asyncio.run(serve(args.port, not args.no_browser))
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0
