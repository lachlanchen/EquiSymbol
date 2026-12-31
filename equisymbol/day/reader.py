"""Run the visual desk with two additional, independently restored CPU readers."""

from __future__ import annotations

import argparse
import asyncio
import gc
import sys
from time import perf_counter

from . import styles, visual, workbook
from .desk import check
from .unified_answers import Unified
from .workbook_models import HOME

KEY = "values"
INDEX = HOME / "return-value/cloze.json"
PIN = "6c9b8c73ae7088f931ec5fff1c29795738df4a2359d5085d1970d75e9bf08f37"
VERIFIED = "8132af53ce0e5448eb97e15d8de16ef23c75e288dfa3dfe75a32bca45b5cc75f"
OPTION = dict(
    title="English & Chinese · Read or calculate a number",
    title_zh="中英文 · 查找或计算数值",
    can_decline=True,
    previous=False,
    pin=PIN,
    verification=VERIFIED,
    research=True,
    purpose="Ask about one number in a short passage. Inspect the original numbers and the chosen operation. Tested mainly on Chinese print.",
    purpose_zh="在一小段文字中询问一个数值。请核对原图中的数字和所选运算。主要在中文印刷文本上测试。",
)


class Desk(styles.Desk):
    """One resident model. Changing the reader frees its predecessor before restore."""

    def about(self):
        info = super().about()
        lens = info["lens"]
        lens["readers"] = {**lens["readers"], KEY: OPTION.copy()}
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


def main():
    parser = argparse.ArgumentParser(
        description="Read a page or a glyph stream on the CPU. Check the evidence and reuse the marks."
    )
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=visual.PORT)
    parser.add_argument(
        "--check", action="store_true", help="Restore the two added models and exit."
    )
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a local port between 1024 and 65535.")
    import torch

    torch.set_num_threads(1)
    try:
        desk = Desk()
        if args.check:
            for key in (styles.KEY, KEY):
                desk.load(key)
                print(key, desk.about()["lens"]["readers"][key]["pin"], flush=True)
        else:
            asyncio.run(styles.serve(desk, args))
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, ValueError) as err:
        print(err, file=sys.stderr)
        return 1
    return 0
