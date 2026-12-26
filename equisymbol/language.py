"""One visible input and output boundary for a local language model.

    from equisymbol.language import open_model
    with open_model() as model:
        result = model.ask("Which two cities are connected?", page=photo_bytes)
        print(result.text, result.stop)
        result.save("my-reading")
        another = model.ask("Translate this to Chinese.", page=result.eqg)

Each ask is a new reading. There is no conversation cache, external call or
implicit access to a previous answer. Carry a response over as a visible page.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
from threading import RLock
from types import MappingProxyType

from PIL import Image
from radial import stream_exchange
from radial.ilm.tokens import Pieces, lexicon
from radial.stream_folio import Folio, png

from . import glyph_page
from .visible_reply import Carrier
from .visual_dialogue import exchange, fragment_page, ink, reading


def _sha(data):
    return sha256(data).hexdigest()


def _receive(data):
    packet = Carrier.receive(lexicon(), data)
    if packet.corrections:
        raise ValueError("The stream needed correction. Supply intact glyphs.")
    return packet


@dataclass(frozen=True, slots=True, init=False, repr=False)
class Source:
    """A strip, or an ordered set of strips with positions.

    An image with no detected words is still a complete page. Coordinates
    and residual ink are part of that message. Names and text are not.
    """

    files: MappingProxyType

    def __init__(self, files):
        data = dict(files)
        if any(not isinstance(v, bytes) for v in data.values()):
            raise TypeError("The marks must be immutable bytes")
        object.__setattr__(self, "files", MappingProxyType(data))
        self.read()

    def __repr__(self):
        kind = "page" if "page.bin" in self.files else "strip"
        return f"Source({kind}, {sum(len(v) for v in self.files.values())} bytes)"

    @property
    def glyphs(self):
        """Question tiles or the positioned proposals on a photograph."""
        return self.read().glyphs

    def replace(self, index, mark):
        """Edit one tile. If positioned, preserve the other marks and residual ink."""
        return see(self.read().replace(index, mark))

    def read(self):
        if set(self.files) == reading.FLAT:
            return reading.restore(self.files)
        return reading.take(fragment_page.Stream.unpack(self.files).layers())

    @classmethod
    def open(cls, path):
        """Read a saved directory or standalone EQG without a model."""
        p = Path(path)
        if p.is_file():
            return cls({"glyphs.eqg": exchange.raw(p, 32 << 20)})
        if (p / "glyphs.eqg").is_file():
            if (p / "page.bin").exists():
                raise ValueError("Ambiguous marks")
            return cls.open(p / "glyphs.eqg")
        return cls(glyph_page.read(p).pack())

    @property
    def image(self):
        return self.read().picture()

    def fit(self, budget=896, *, margins_only=False):
        """Return a reversible sampling view for a printed page, with its scale bounds."""
        from .visual_dialogue.page_budget import project

        if "page.bin" not in self.files:
            raise ValueError("Use a positioned page")
        return project(self.image, budget, margins_only=margins_only)

    def save(self, path):
        """Write a new directory which can be reopened on another machine."""
        if set(self.files) != reading.FLAT:
            glyph_page.save(path, fragment_page.Stream.unpack(self.files))
        else:
            data = dict(self.files)
            exchange.save(path, dict(files={k: _sha(v) for k, v in data.items()}), data)
        if Source.open(path) != self:
            raise ArithmeticError("Damaged source archive")


def see(value, *, camera=None):
    """Prepare an anonymous source, also available without language weights.

    A str is a literal question. A Path denotes an image, a saved source
    directory, or an EQG file. Supply token sequences as Pieces.native(ids)
    or Pieces.partner(ids) so that vocabulary choice is always explicit.
    """
    if isinstance(value, Source):
        return value
    if isinstance(value, Reply):
        if value.eqg is None:
            raise ValueError("That request produced no stream")
        value = value.eqg
    if isinstance(value, Path):
        if value.is_dir():
            return Source.open(value)
        value = exchange.raw(value, 32 << 20)
    if isinstance(value, Carrier):
        value = value.payload
    if isinstance(value, fragment_page.Stream):
        return Source(value.pack())
    if isinstance(value, Image.Image):
        value = png(value)
    if isinstance(value, bytes):
        if value.startswith(stream_exchange.MAGIC):
            return Source({"glyphs.eqg": value})
        # Always use the in-model region detector and preserve residual ink.
        stream = glyph_page.scan(value, camera)
        source = Source(stream.pack())
        image = ink.photo(value)
        restored = source.image
        if restored.size != image.size or restored.tobytes() != image.tobytes():
            raise ArithmeticError("Only a lossless reading may continue")
        return source
    if isinstance(value, (list, tuple)):
        raise TypeError("Use Pieces.native(ids) or Pieces.partner(ids)")
    item = reading.take(value)
    if item.page is None:
        source = Source(item.assets())
    else:
        source = Source(fragment_page.Stream.extract(item.page).pack())
    if source.read() != item:
        raise ArithmeticError("The source changed during transmission")
    return source


@dataclass(frozen=True, slots=True, repr=False)
class Reply:
    """The returned marks and their receipt. Text is a view of those marks."""

    packet: Carrier | None
    report: dict
    files: MappingProxyType

    @property
    def ids(self) -> tuple[int, ...] | None:
        """Native token sequence only when it captures the full visual reply."""
        if self.packet is None or self.packet.unidentified:
            return None
        return self.packet.addresses

    def __repr__(self):
        n = 0 if self.glyphs is None else len(self.glyphs)
        return f"Reply({n} glyphs, stop={self.stop!r})"

    @property
    def eqg(self) -> bytes | None:
        return None if self.packet is None else self.packet.payload

    @property
    def glyphs(self) -> Folio | None:
        return None if self.packet is None else self.packet.ink

    @property
    def png(self) -> bytes | None:
        return self.files.get("answer.png")

    @property
    def text(self) -> str | None:
        if self.packet is None:
            return None
        # Unicode object replacement is only a display hint. Keep the
        # original historical strokes and their order in the packet.
        return "".join(c if c is not None else "\ufffc" for c in self.packet.characters)

    @property
    def stop(self):
        return self.report.get("stop")

    def save(self, folder):
        exchange.save(folder, self.report, self.files)


def _reply(info, images, inputs, choice=None):
    # Discard redundant ingress renderings and the old whole-paper layer.
    # Retain the packet actually read by the language model for each input.
    files = {
        k: v for k, v in images.items() if not k.startswith(("question/", "page/"))
    }
    for label, item in inputs.items():
        files.update({f"source/{label}/{k}": v for k, v in item.files.items()})
    if choice is not None:
        decision, packet = choice
        files["route.eqg"] = packet
        info = dict(info, lookup=decision)
    digest = {k: _sha(v) for k, v in files.items()}
    output = _receive(files["answer.eqg"]) if "answer.eqg" in files else None
    if output is not None and "answer.png" not in files:
        raise ArithmeticError("Missing display")
    return Reply(output, dict(info, files=digest), MappingProxyType(files))


def _choice(app, question):
    from .visual_dialogue import reading_edition, reference_action

    with app._gate.turn():
        shared = app._gate.base
        pixels = reading_edition.question(shared.proc, question)
        choice, signal = reference_action.decide(shared.net, shared.proc, pixels)
    letter = reading.opaque(signal)
    if reading.channel(letter).spelling() != ("A" if choice.book else "B"):
        raise ArithmeticError("The pictured reference decision was lost")
    return dict(
        action="illustrate" if choice.book else "ask",
        margin=choice.margin,
        first=choice.first,
        second=choice.second,
    ), signal


class Model:
    """A resident model. Only marks and visible positions pass to the reader."""

    def __init__(self, writers, camera):
        self._lock = RLock()
        self._writers = writers
        self._camera = camera

    def close(self):
        with self._lock:
            self._writers = self._camera = None

    @property
    def about(self):
        with self._lock:
            if self._writers is None:
                raise RuntimeError("Closed model")
            info = self._writers.about
            parts = dict(
                info["components"],
                fragment_detector=sum(p.numel() for p in self._camera.parameters()),
            )
            return dict(info, components=parts, parameters=sum(parts.values()))

    def see(self, value) -> Source:
        with self._lock:
            if self._writers is None:
                raise RuntimeError("Closed model")
            return see(value, camera=self._camera)

    def ask(
        self,
        question,
        *,
        page=None,
        reference=False,
        arm="original",
        limit=192,
        budget=896,
    ):
        """Answer using visual input and output, with no retained answer cache.

        Set reference=True to open the visual dictionary. Set it to 'auto'
        for the two-order model decision on a question without an attachment.
        If a reference was requested but no title was found, preserve that
        outcome with eqg=None. A turn never retries with an invented source.
        """
        from . import ilm_memory

        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= 512
        ):
            raise ValueError("Use 1 to 512 decisions")
        if not isinstance(reference, bool) and reference != "auto":
            raise ValueError("Use True, False or 'auto'")
        if reference and (page is not None or arm != "original"):
            raise ValueError(
                "Reference selection needs the Original writer and no page"
            )
        if arm not in ilm_memory.ARMS or arm == "observe":
            raise ValueError("Choose a language writer")
        if not isinstance(budget, int) or budget not in (896, 1280, 2560):
            raise ValueError("Use a budget of 896, 1280 or 2560 page positions")
        if budget != 896 and (
            reference
            or page is None
            or arm not in ("original", "ink", "plane", "gain", "tile")
        ):
            raise ValueError(
                "The larger field needs an attached page and a compatible reader"
            )
        with self._lock:
            inputs = {"question": self.see(question)}
            q = inputs["question"].read()
            item = route = None
            if page is not None:
                inputs["page"] = self.see(page)
                item = inputs["page"].read()
            if reference == "auto":
                route = _choice(self._writers.app, q)
                mode = route[0]["action"]
            else:
                mode = "illustrate" if reference else "ask"
            if budget == 896:
                info, files = self._writers.issue(
                    arm, q, page=item, limit=limit, mode=mode, sight=True
                )
            else:
                from . import reading_recipes
                from .visual_dialogue import reading_edition

                with reading_recipes.writer(self._writers.app, arm) as engine:
                    res = engine.read(
                        q, page=item, sight=True, mode=f"full{budget}", limit=limit
                    )
                    info, files = res.export()
                    files["answer.png"], info["boxes"] = reading_edition.printed(
                        res.answer.displayed
                    )
                    info.update(
                        operation=mode, writer=arm, system=self._writers.app.about
                    )
            info["page_budget"] = budget if page is not None else None
            # Preserve any per-arm parameter counts in the original receipt.
            return _reply(
                dict(info, boundary=self.about["components"]["fragment_detector"]),
                files,
                inputs,
                choice=route,
            )


@contextmanager
def open_model(device="0", *, folder=None, shelf=False):
    """Open one local copy in a fresh process, before the first GPU operation."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import cv2
    import torch
    from . import ilm_memory, study_reader

    deterministic = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    precision = torch.get_float32_matmul_precision()
    tf32 = torch.backends.cudnn.allow_tf32
    threads = torch.get_num_threads()
    cv_threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        with study_reader.opened(
            str(device), folder, shelf=shelf, columns="auto" if shelf else "off"
        ) as app:
            model = Model(ilm_memory.Writers(app), glyph_page.public_detector())
            try:
                yield model
            finally:
                model.close()
    finally:
        torch.backends.cudnn.allow_tf32 = tf32
        torch.set_float32_matmul_precision(precision)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn)
        torch.set_num_threads(threads)
        cv2.setNumThreads(cv_threads)


__all__ = ["Model", "Source", "Reply", "Pieces", "see", "open_model"]
