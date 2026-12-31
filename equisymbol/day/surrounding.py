"""A CPU reader with one optional two-sided predictor on the original cuts."""

from __future__ import annotations

import gc
from hashlib import sha256
from time import perf_counter

from . import reader, styles, workbook
from .desk import check

KEY = "surrounding"
CERTIFICATE = "82452e6d80bda51b1d9e661b38ed97c3d73c9cc10e0cd40593ecfdc31716f08c"
DENSE = "637c30b4c6e3b093c61f471c1d8ee52b1bc6afdcfcb1742a7f7ac615bd8215e9"
OPTION = dict(
    title="Chinese · Read both sides of a mark",
    title_zh="中文 · 结合前后字形",
    previous=True,
    research=True,
    pin=CERTIFICATE,
    purpose="Try horizontal Chinese print. The reader uses both neighbours and may change a name or number. Inspect the original. It missed most answers in calligraphic print.",
    purpose_zh="用于横排中文印刷体。结合前后字形判断时可能改错人名或数字，请核对原图。在仿手写字体上，大多数问题仍然答错。",
)


def predictor(file, hole):
    from safetensors.torch import load
    from ..side_predictor import Reader

    if file.stat().st_size > 16 << 20:
        raise ValueError("Unexpected glyph predictor size")
    blob = file.read_bytes()
    if sha256(blob).hexdigest() != DENSE:
        raise ValueError("The two-sided glyph predictor has changed")
    if hole != 96:
        raise ValueError("Unexpected optical alphabet")
    net = Reader("dense", hole - 96)
    net.load_state_dict(load(blob), strict=True)
    return net.requires_grad_(False).eval().cache()


def load():
    from .. import side_camera, stream_camera

    previous = styles.load()
    camera = previous.sensor
    path = reader.HOME / "two-sided-ink/dense.safetensors"
    dense = predictor(path, camera.hole)
    sensor = side_camera.Camera(camera.camera, camera.links, {"dense": dense}, "dense")
    return stream_camera.Reader.load(
        shared=previous.base, sensor=sensor, device="cpu", graphs=False
    )


class Desk(reader.Desk):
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
            return dict(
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
