"""Ask questions about a printed Chinese page. Check the selected marks against the picture."""

import asyncio
import gc
import json
import sys
from argparse import ArgumentParser
from hashlib import sha256
from time import perf_counter

from . import paragraphs, reader, styles, surrounding, workbook
from .desk import check

KEY = "glance"
CERTIFICATE = "e2836a9a0e3dc6f8bc7bacb45e8c68857eb5ade57d95a1ea3ee0abb31fda370f"
STRENGTH = "588b71245096fa893b3cd934acfd27cbda4304a558442083b46589099642a639"
BRUSH = "3e9d76aff465c4a960e052949e051d0add7f684a2fc406d070f62ceb293e2ace"
OPTION = dict(
    title="Chinese · Look again",
    title_zh="中文 · 回看字形",
    previous=True,
    research=True,
    pin=CERTIFICATE,
    purpose="Try a picture of horizontal Chinese print. The reader checks uncertain marks against their original shapes. It still misses most answers in calligraphic print. Check names and numbers.",
    purpose_zh="可输入横排中文图片。遇到难辨的字，阅读器会回看原图。仿手写体上的问题大多仍会答错，请核对人名和数字。",
)


def strength(raw):
    if sha256(raw).hexdigest() != STRENGTH:
        raise ValueError("The second look calibration has changed.")
    data = json.loads(raw)
    if data["denominator"] != 8 or data["brush"] != BRUSH:
        raise ValueError("Unexpected character reader")
    return data["step"]


def load():
    from .. import local_glance, stream_camera

    step = strength((reader.HOME / "local-glance/strength.json").read_bytes())
    base = styles.load()
    first = base.sensor
    dense = surrounding.predictor(
        reader.HOME / "two-sided-ink/dense.safetensors", first.hole
    )
    glass = local_glance.Glass.load(
        reader.HOME / "handwriting/character/export/reader.json", BRUSH, first.camera
    )
    sensor = local_glance.Camera(first.camera, dense, glass, step)
    return stream_camera.Reader.load(
        shared=base.base, sensor=sensor, device="cpu", graphs=False
    )


class Desk(paragraphs.Desk):
    def about(self):
        doc = super().about()
        lens = doc["lens"]
        lens["readers"] = {**lens["readers"], KEY: OPTION.copy()}
        return doc

    def load(self, key):
        if key != KEY:
            return super().load(key)
        if self.key == key and self.engine is not None:
            return False
        self.key = self.engine = None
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
            clock = perf_counter()
            row, received = paragraphs.reopen(row)
            opened = perf_counter()
            check(cancel)
            (fmt, page), (channel, ask), history = workbook.inputs(
                dict(row, reader="printed")
            )
            if self.key != KEY and pulse:
                pulse("restore")
            before = perf_counter()
            cold = self.load(KEY)
            loaded = perf_counter()
            check(cancel)
            if pulse:
                pulse("read")
            record = workbook.Record()
            result = workbook.strip_answer(
                "printed", self.engine, page, ask, history, record, cancel
            )
            check(cancel)
            end = perf_counter()
            reply = dict(
                native=True,
                reader=KEY,
                release=CERTIFICATE,
                input=fmt,
                question_input=channel,
                offered_previous=history is not None,
                restore_s=loaded - before if cold else 0.0,
                warm_s=end - loaded,
                seconds=end - clock,
                strips=record.strips,
                blobs=record.blobs,
                **result,
            )
            paragraphs.attach(reply)
            reply.update(
                reopened=received, paragraph_s=opened - clock + perf_counter() - end
            )
            check(cancel)
            return reply


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=paragraphs.visual.PORT)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    if not 1024 <= args.port <= 65535:
        p.error("Choose a port between 1024 and 65535.")
    try:
        asyncio.run(paragraphs.serve(Desk(first=KEY), args.port, not args.no_browser))
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
