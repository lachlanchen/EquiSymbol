"""Read, restore and write via one stream of visible glyphs.

The interval reader and the restoration head share the same context network.
The writer is an independent autoregressive decoder with a smaller page stack.
Reading and writing share exactly one optical encoder and spelling head.
An optional post-hoc reading never feeds the spelling back into the writer.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from radial import continuous_page as page, stream_scroll as roll
from radial.ilm import checkpoint, small_pen
from radial.ilm.focus import PageWriter
from radial.stream_folio import Folio
from radial.stream_page_fill import Interpreter
from radial.stream_reading_pixels import coarse, glyph_views
from radial.stream_visual_quotation import blank_question
from radial.stream_scalar import RADIX

from .answering import IntervalReader
from .context_reader import Reader, PARAMETERS, EYE
from .glyph_projection import Posterior
from .model import Model, _layout, _Compact
from .vision import VisualInput


class _Windows(IntervalReader):
    """Preserve native one-window ordering. Align longer pages on common candidates."""

    @torch.inference_mode()
    def select(self, question, source, mode="aligned"):
        if mode not in ("aligned", "erased"):
            raise ValueError("Choose aligned or erased")
        cells, coords = page.identity(question, source)
        if len(coords) == 1:
            return super().select(question, cells, mode=mode)
        q = question.strip_labels()

        def bands():
            for i, j in coords:
                view = self.reader.observe([(q, Folio(cells[i:j]).strip_labels())])
                visible = blank_question(view.page) if mode == "erased" else view.page
                values = self.reader.layer(visible, view.bank).reshape(-1, roll.WIDTH)
                yield values[len(q) : len(q) + j - i].float().cpu().numpy()

        selected, _ = roll.combine(len(q), len(cells), bands(), ("aligned",))
        return page.transport(cells, selected["aligned"])


class _IntegratedPen(_Compact):
    def __init__(self, writer, pin, context, device):
        path, kind = _layout(writer, pin)
        if kind != "small":
            raise ValueError("Expected the compact visual writer")
        super().__init__(path, pin, device=device, projection=None)
        # Both individual components authenticate an encoder. Compare them before
        # releasing the duplicate. Both input routes then use the exact same object.
        other = self.writer.camera.state_dict()
        eye = context.eye.state_dict()
        if other.keys() != eye.keys() or not all(torch.equal(eye[k], other[k]) for k in eye):
            raise ValueError("Mismatched optical encoders")
        self.writer.camera = context.eye
        self.reader = Interpreter(context.layer.names, weights=context.fit)

    @property
    def readout(self):
        return self.reader


@dataclass(frozen=True)
class Completion:
    """Pictures in request order, and the complete tape with the replacements."""

    sites: tuple[int, ...]
    visual: Folio
    filled: Folio
    spelling: Posterior | None


class VisualLanguage(Model):
    """One loaded model with explicit read(), complete() and write() operations.

    prepare(*parts) accepts text, Pieces, Folio, raw glyphs, PNGs or previous
    scenes. Keep its .original and .working members when the distinction
    between camera crops and the proposed glyphs matters. A prior response's
    .visual or .evidence is a valid input to any of the operations.
    """

    def __init__(self, context, pen, layer, device):
        if pen.writer.camera is not context.eye or pen.readout.net is not context.layer.names:
            raise ValueError("Require one optical encoder and one readout")
        super().__init__(pen, layer=layer, device=device)
        self.context = context
        self.selector = _Windows(context)

    @classmethod
    def load(cls, reader_weights, reader_sha256, writer_weights, writer_sha256, *, arm, device="cpu"):
        """Verify both released state digests. No teacher or web service is needed."""
        context = Reader.load(Path(reader_weights), arm=arm, checksum=reader_sha256, device=device)
        pen = _IntegratedPen(writer_weights, writer_sha256, context, device)
        return cls(context, pen, VisualInput(device=device, match=False), device)

    @classmethod
    def pretrained(cls, *, device="cpu", camera=None, directory=None, checksum=None, reuse=None):
        """Restore the complete local model. This method performs no downloads.

        An installed visual release contains both the measurements and the
        selected camera. A caller can also supply the distribution directory
        and its independent model.json digest. The optional camera selection
        changes only the optical line reader.
        """
        import json
        from hashlib import sha256
        from radial.ilm.tokens import ROOT

        if directory is None:
            root = ROOT / "models/glyph-stream/visual"
        else:
            root = Path(directory)
            if not checksum:
                raise ValueError("Provide the expected digest for an external model.json")
        if checksum is None:
            try:
                checksum = (root / "model.sha256").read_text(encoding="ascii").strip()
            except FileNotFoundError as exc:
                raise FileNotFoundError(
                    "This installation has no visual model. Install the visual release, "
                    "or use VisualLanguage.load with explicit checkpoint hashes."
                ) from exc

        raw = (root / "model.json").read_bytes()
        if not checksum or sha256(raw).hexdigest() != checksum:
            raise ValueError("Changed visual manifest")
        data = json.loads(raw)
        if data.get("format") != "equisymbol/visual/1":
            raise ValueError("Incompatible visual manifest")
        if camera is None:
            camera = data["default_camera"]
        if camera not in ("local", "joint"):
            raise ValueError("Choose the local or joint line camera")
        weights = data["weights"]
        model = cls.load(
            root / "reader.safetensors",
            weights["reader"],
            root / "writer.safetensors",
            weights["writer"],
            arm="shared",
            device=device,
        )
        if reuse is None:
            reuse = data.get("reuse", {}).get(camera, False)
        if not isinstance(reuse, bool):
            raise ValueError("Use a Boolean for reuse")
        if reuse:
            from .visual_cache import compile_reader

            if "optical" not in weights:
                raise ValueError("This bundle contains no compiled optical table")
            features = (root / "joint.safetensors", weights["joint"]) if camera == "joint" else None
            model = compile_reader(model, root / "optical.bin", weights["optical"], camera=features)
        elif camera == "joint":
            model = model.with_features(root / "joint.safetensors", weights["joint"])
        totals = model.inventory()
        if (
            totals["camera_mode"] != camera
            or totals["camera_file"] != weights[camera]
            or totals["total"] != data["parameters"][camera]
        ):
            raise ValueError("Incorrect model inventory")
        return model

    def with_features(self, weights, sha256):
        """Exchange the line layer. Both instances still share the entire reader and writer."""
        from .visual_features import FeatureReader

        camera = FeatureReader.load(self.context, weights, sha256)
        scans = VisualInput(
            device=self.device, weights=(Path(weights), sha256), reader=camera, match=False
        )
        return type(self)(self.context, self.writer, scans, self.device)

    @cached_property
    def model(self):
        return PageWriter(layer=self.layer, reader=self.selector, pen=self.writer, device=self.device)

    @torch.inference_mode()
    def posterior(self, pictures):
        """Project only the visible cells. Omit this step for an unlabelled answer.

        The readout was trained on opaque 16-pixel stamps. Other shapes use
        the camera's 16-pixel view, and can be outside its working alphabet.
        A score can be high on a wrong reading. Keep the original picture.
        """
        if not isinstance(pictures, Folio):
            raise TypeError("Supply a Folio of output pictures")
        visible = pictures.strip_labels()
        chunks = []
        for i in range(0, len(visible), 512):
            parts = []
            for g in visible.cells[i : i + 512]:
                p = g.pixels()
                if (
                    (g.height, g.width) == (16, 16)
                    and (p[:, :, 3] == 255).all()
                    and (p[:, :, :3] == p[:, :, 0:1]).all()
                ):
                    parts.append(255 - p[:, :, 0])
                else:
                    parts.append(coarse(glyph_views(g)[0][None])[0])
            data = torch.as_tensor(np.stack(parts), device=self.context.device).flatten(1)
            chunks.append(self.context.layer.name(data.float() / 255))
        logits = (
            torch.cat(chunks) if chunks else torch.empty((0, sum(RADIX)), device=self.context.device)
        )
        return Posterior(visible, logits)

    def complete(self, source, sites, *, pictures_only=False):
        """Hide the specified cells before prediction. Keep all other marks untouched."""
        x = self.prepare(source).working.visual
        indexes = tuple(sites)
        marks = self.context.render(x, indexes)
        named = None if pictures_only else self.posterior(marks)
        cells = list(x.cells)
        for pos, g in zip(indexes, marks.cells, strict=True):
            cells[pos] = g
        return Completion(indexes, marks, Folio(tuple(cells)), named)

    def inspect(self, question, source, sites, *, reveal=False, pictures_only=False):
        """Draw the requested source positions with a preceding visual cue."""
        if reveal:
            raise ValueError("Use the original scene separately to compare hidden shapes")
        lead = self.prepare(question).working.visual
        body = self.prepare(source).working.visual
        indices = tuple(sites)
        if any(not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(body) for i in indices):
            raise ValueError("Use zero-based positions in the source field")
        joined = Folio(lead.cells + body.cells)
        out = self.complete(joined, (i + len(lead) for i in indices), pictures_only=pictures_only)
        return Completion(indices, out.visual, Folio(out.filled.cells[len(lead) :]), out.spelling)

    def inventory(self):
        """Materialize the scan layer too. Count weights by distinct storage."""
        eye = self.context.eye
        if (
            self.writer.writer.camera is not eye
            or self.writer.readout.net is not self.context.layer.names
        ):
            raise ArithmeticError("The two legs no longer share the optical and spelling weights")
        paths = dict(
            eye=eye,
            trunk_and_heads=self.context.layer,
            writer=self.writer.writer.model,
            line_camera=self.layer.eye.net,
        )
        counts = {}
        unique = {}
        fixed = {}
        for k, net in paths.items():
            if net.training:
                raise ValueError("Require frozen serving networks")
            counts[k] = sum(p.numel() for p in net.parameters())
            for p in net.parameters():
                pointer = p.untyped_storage().data_ptr()
                if pointer in unique:
                    raise ValueError("Duplicate storage inside independent components")
                unique[pointer] = p
            for t in net.buffers():
                if t.numel():
                    fixed[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        from .visual_features import FeatureReader, PARAMETERS as CAMERA

        features = isinstance(self.layer.eye, FeatureReader)
        if features and self.layer.eye.context != self.context.fit:
            raise ValueError("Stale visual references")
        n = sum(counts.values())
        if counts != dict(
            eye=EYE,
            trunk_and_heads=PARAMETERS - EYE,
            writer=small_pen.PARAMETERS,
            line_camera=CAMERA if features else 247220,
        ):
            raise ValueError("Unexpected visual model size")
        return dict(
            **counts,
            total=n,
            learned_bytes=sum(t.numel() * t.element_size() for t in unique.values()),
            buffer_storage_bytes=sum(fixed.values()),
            reader_weights=self.context.fit,
            writer_weights=self.writer.digest,
            camera_file=self.layer.weights[1],
            optical_table=getattr(getattr(self.context, "fixed", None), "signature", None),
            camera_mode=self.layer.eye.learning if features else "local",
            visual_cache=self.layer.eye.space.memory() if features else None,
            palette=checkpoint.BANK,
            arm=self.context.arm,
            shared_spelling=sum(p.numel() for p in self.writer.readout.net.parameters()),
            locked=not any(p.requires_grad for p in unique.values()),
        )
