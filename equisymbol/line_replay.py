"""Reuse the circuit for a line shape while rereading the page from pixels.

Both the inference context and this sensor have one serial owner. Replaying a
shape never gives a second page access to earlier proposals or optical cuts.
"""

from __future__ import annotations
from ctypes import CDLL, c_void_p, c_size_t, c_int
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from struct import unpack_from
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import subprocess

from PIL import Image
import numpy as np
import torch

from . import line_capture as lines, quick_reading
from .stream_camera import Reader as Plain

PNG = b"\x89PNG\r\n\x1a\n"


@lru_cache(maxsize=1)
def decoder():
    """Compile once per process. A machine without this dependency uses Pillow."""
    code = Path(__file__).with_name("screen_rgb.cpp")
    try:
        with TemporaryDirectory(prefix="rgb-") as directory:
            path = Path(directory) / "rgb.so"
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-std=c++17",
                    "-march=native",
                    "-fPIC",
                    "-shared",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    str(code),
                    "-ldeflate",
                    "-o",
                    str(path),
                ],
                timeout=45,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            api = CDLL(str(path))
            api.screen_rgb.argtypes = [c_void_p, c_size_t, c_int, c_int, c_void_p]
            api.screen_rgb.restype = c_int
            return api, sha256(path.read_bytes()).hexdigest()
    except (OSError, subprocess.SubprocessError):
        return None, None


def png(raw):
    """Opaque RGB, critical chunks only. None means defer to the full reader."""
    if not (
        isinstance(raw, bytes)
        and 57 <= len(raw) <= 32 << 20
        and raw.startswith(PNG)
        and raw[24:29] == b"\x08\x02\x00\x00\x00"
    ):
        return None
    w, h = unpack_from(">II", raw, 16)
    if max(w, h) > 32768 or min(w, h) < 2 or w * h > 16_000_000:
        return None
    lib = decoder()[0]
    if lib is None:
        return None
    out = np.empty((h, w, 3), dtype=np.uint8)
    if lib.screen_rgb(raw, len(raw), w, h, out.ctypes.data):
        return Image.fromarray(out)
    return None


def project(pic):
    """One grayscale conversion for both baseline selection and line recognition."""
    gray = pic.convert("L")
    counts = np.asarray(gray.histogram(), dtype="f8")
    plane = np.asarray(gray)
    if counts[:128].sum() > counts[128:].sum():
        counts = counts[::-1]
        ink = plane
        plane = 255 - plane
    else:
        ink = 255 - plane
    w = counts.cumsum()
    m = (counts * np.arange(256)).cumsum()
    delta = m * w[-1] - w * m[-1]
    threshold = (np.square(delta) / np.maximum(w * (w[-1] - w), 1)).argmax()
    return ink, lines.geometry._rows(plane <= min(224, threshold))


def packet(camera, image):
    ink, rects = project(image)
    if len(rects) > lines.MAX_ROWS:
        raise ValueError("Use fewer text lines")
    jobs = [lines.a.fit_ink(ink[y:b, x:r], limit=lines.a.BOUND) for x, y, r, b in rects]
    paths = camera._paths(jobs)
    cuts = [
        lines.align(p, f, w, ink)
        for p, f, (_, w) in zip(paths, rects, jobs, strict=True)
    ]
    return lines.merge(image, ink, cuts)


@dataclass(frozen=True)
class _Circuit:
    run: torch.cuda.CUDAGraph
    picture: torch.Tensor
    scores: torch.Tensor


class _Eye:
    """Only cache complete and unpadded batch dimensions from the original sensor."""

    def __init__(self, model):
        self.network = model
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Expected the frozen line detector")
        self.circuits = {}
        self.seen = set()
        self.build_ns = self.hits = self.plain = 0

    def _record(self, x):
        start = perf_counter_ns()
        with torch.cuda.device(x.device):
            lane = torch.cuda.Stream()
            current = torch.cuda.current_stream()
            lane.wait_stream(current)
            with torch.cuda.stream(lane):
                frame = torch.empty_like(x)
                frame.zero_()
                # Establish workspaces on a side stream with no source pixels.
                for _ in range(2):
                    self.network(frame)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=lane):
                    scores = self.network(frame)
            current.wait_stream(lane)
        self.build_ns += perf_counter_ns() - start
        return _Circuit(graph, frame, scores)

    def __call__(self, x):
        if (
            not x.is_cuda
            or x.dtype != torch.uint8
            or not x.is_contiguous()
            or x.numel() > 524288
            or not torch.is_inference_mode_enabled()
            or torch.is_autocast_enabled()
        ):
            self.plain += 1
            return self.network(x)
        shape = (x.device, tuple(x.shape), torch.get_float32_matmul_precision())
        if shape not in self.circuits:
            if shape not in self.seen or len(self.circuits) >= 32:
                self.plain += 1
                if len(self.seen) < 256:
                    self.seen.add(shape)
                return self.network(x)
            self.circuits[shape] = self._record(x)
        graph = self.circuits[shape]
        graph.picture.copy_(x)
        graph.run.replay()
        graph.picture.zero_()
        self.hits += 1
        # _paths consumes these scores synchronously before the next launch.
        return graph.scores


class Reader(quick_reading.Reader):
    """Same page/question interface, including glyphs, tokens and live follow-ups."""

    def __init__(self, base, sensor, *, graphs=True):
        if type(sensor) is not lines.Camera:
            raise TypeError("Expected the original line camera")
        self.circuit = _Eye(sensor.network) if graphs else None
        if self.circuit is not None:
            sensor = lines.Camera(self.circuit, sensor.device, sensor.release)
        super().__init__(base, sensor, indexed=True)
        self.rgb = self.standard = 0

    @classmethod
    def load(cls, *, device="cpu", shared=None, sensor=None, graphs=False):
        plain = Plain.load(device=device, shared=shared, sensor=sensor, graphs=graphs)
        return cls(plain.base, plain.sensor, graphs=graphs)

    @torch.inference_mode()
    def read(self, source):
        with self.lock:
            pic = png(source)
            if pic is None:
                self.standard += 1
                return super().read(source)
            self.rgb += 1
            return self.capture(packet(self.sensor, pic))

    def usage(self):
        r = self.circuit
        return dict(
            rgb=self.rgb,
            ordinary=self.standard,
            circuits=0 if r is None else len(r.circuits),
            build_ns=0 if r is None else r.build_ns,
            launches=0 if r is None else r.hits,
            other_launches=None if r is None else r.plain,
        )
