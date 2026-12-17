"""Visual phrase reader. Provide uncut photos, text or a stream of marks.

Read first. A reply contains the original interval, the camera's proposed
forms, and the position even when there is no spelling for some pictures.
The inherited pen is available through system.language.write.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file

from radial.stream_folio import Folio
from PIL import Image
from radial.stream_unlabelled_reader import camera
from radial.stream_visual_encoder import Names

from . import visual_cache, visual_features
from .alphabet_attention import QuestionInput, sequential
from .context_reader import optical
from .model import Model
from .page_flow import FlowReader
from .phrase_execution import Execution
from .phrase_reader import Reader
from .phrase_runs import Lexicon, LIMIT
from .reading_session import Layer, _Fixed, _PageReader
from .uncertain_page import Reply
from .vision import VisualInput
from .visual_language import _IntegratedPen
from .visual_moments import Bands
from .visual_runs import expected


def verified(path, pin):
    if not pin or sha256(Path(path).read_bytes()).hexdigest() != pin:
        raise ValueError(f"Changed model asset {Path(path).name}")
    return Path(path)


def load_part(module, state, prefix=None):
    if prefix is not None:
        state = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    expected = module.state_dict()
    if set(state) != set(expected) or not all(
        t.shape == expected[k].shape and t.dtype == expected[k].dtype and torch.isfinite(t).all()
        for k, t in state.items()
    ):
        raise ValueError("Incorrect saved weights")
    module.load_state_dict(state)
    return module.eval().requires_grad_(False)


def language(pen, projection, vision, table, device):
    file, pin = projection
    weights = load_file(str(verified(file, pin)))
    front = nn.Sequential(
        nn.LayerNorm(384), nn.Linear(384, 256), nn.GELU(), nn.Linear(256, 128), nn.LayerNorm(128)
    )
    projector = load_part(front, weights, "encoder.optical.").to(device)
    names = load_part(Names(), weights, "names.").to(device)
    lens = camera(device=device)
    ctx = SimpleNamespace(
        layer=SimpleNamespace(encoder=SimpleNamespace(optical=projector), names=names),
        device=device,
        fit=pin,
        eye=lens,
    )
    writer = _IntegratedPen(*pen, ctx, device)
    cache = visual_cache.Table.restore(visual_cache.references(), Path(table[0]).read_bytes(), table[1])
    net = visual_features.restore(*vision, device)
    detector = visual_features.FeatureReader(net, cache.space(ctx), vision[1])
    layer = VisualInput(device=device, weights=vision, reader=detector, match=False)
    shared = Model(writer, layer=layer, device=device)
    if writer.writer.camera is not lens or writer.readout.net is not names:
        raise ValueError("Expected shared pen and input optics")
    return shared, cache, projector


@dataclass(frozen=True)
class Observed:
    field: object
    question: Folio
    head: torch.Tensor | None
    optics: torch.Tensor | None
    structure: np.ndarray | None
    keys: np.ndarray | None

    def answer(self, execution, mode="runs", *, erase=False):
        if self.head is None or mode != "runs":
            raise ValueError("A full reading requires a valid visual field")
        q = len(self.question)
        features = self.head
        key = self.keys
        detail = self.structure
        if erase:
            features = torch.zeros_like(features)
            key = key.copy()
            key[:q] = 0
            detail = detail.copy()
            detail[:, 8:] = 0
        rows = torch.cat((features, self.optics), 0)
        i, j, prob, _ = execution(key, rows, detail, q)
        original = self.field.stream(i, j)
        if isinstance(self.field, (_Fixed, Layer)):
            proposed = self.field.stream(i, j, proposed=True)
        else:
            proposed = Folio(
                tuple(
                    self.field.register[int(k)] if k >= 0 else raw
                    for k, raw in zip(self.field.choices[i:j], original.cells, strict=True)
                )
            )
        return Reply(original, proposed, i, j, prob, self.field)


# FlowReader supplies the fast page geometry. _PageReader computes identical
# entries of a repeated CPU question once before extending the columns.
class System(FlowReader, _PageReader):
    """Serial requests with one image reader, one language path and one pen."""

    @torch.inference_mode()
    def __init__(self, net, *, layer, cache, projection, lexicon, hashes, capture=False):
        self.language = layer
        self.model = QuestionInput(layer)
        self.reader = net
        self.eye = layer.layer.eye.net
        self.projector = projection
        self.device = next(net.parameters()).device
        self.bands = Bands(self.eye, self.device)
        self.space = layer.layer.eye.space
        self.register = self.space.register
        self.cache = cache
        self.attention = Execution(net, lexicon, capture=capture)
        self.shapes = {key: i + 1 for i, key in enumerate(hashes)}
        if len(self.shapes) != len(hashes) or any(len(k) != 64 for k in hashes) or len(hashes) >= 65536:
            raise ValueError("Only distinct shape digests are valid")
        if int(lexicon.nodes[:, 0].max()) > len(hashes):
            raise ValueError("Unknown key in the physical vocabulary")
        # One extra item at the right: a rejected camera choice (-1) always
        # addresses the unknown path, even if the original resembles a slot.
        self.rank = np.asarray([self._key(g) for g in self.register] + [0], dtype=np.uint16)
        if self.rank[0] != lexicon.gap:
            raise ValueError("Unassigned word space")
        slots = self.space.slots
        self.embeddings = self.space.observations.index_select(0, slots)
        self.known = {visual_cache.identity(self.register[i]): j for j, i in enumerate(slots.tolist())}
        if len(self.known) != len(slots) or int(slots[0]) != 0:
            raise ValueError("Camera identity disagreement")
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.scale = self.eye.scale()
        self.keys = self.space.keys.to(dtype).contiguous()
        self.values = self.embeddings[:, :128].to(dtype).contiguous()
        self.empty = torch.zeros_like(self.embeddings[:1])
        self.sparse = True
        self.contraction = sequential
        if self.device.type == "cuda":
            from .alphabet_tiles import contract

            self.contraction = contract
        self.aux_bytes = self.bands.bytes + self.attention.bytes + self.rank.nbytes
        storage = {}
        for t in (
            self.keys,
            self.values,
            self.embeddings,
            self.empty,
            self.cache.rows,
            self.space.observations,
            self.space.keys,
            self.space.slots,
            self.space.labels,
        ):
            storage[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        self.aux_bytes += sum(storage.values())

    @classmethod
    @torch.inference_mode()
    def assemble(cls, *, phrases, reader, pen, projection, vision, table, device="cpu", capture=False):
        lexicon = json.loads(verified(*phrases).read_bytes())
        trie = Lexicon(lexicon["keys"], lexicon["scores"])
        net = Reader(len(trie.scores))
        load_part(net, load_file(str(verified(*reader))))
        device = torch.device(device)
        layer, cache, front = language(pen, projection, vision, table, device)
        result = cls(
            net.to(device),
            layer=layer,
            cache=cache,
            projection=front,
            lexicon=trie,
            hashes=lexicon["hashes"],
            capture=capture,
        )
        result.inventory()
        return result

    @classmethod
    def load(cls, manifest, checksum, *, device="cpu", capture=False):
        """Verify the complete inference package before allocating the reader."""
        from radial.stream_unlabelled_reader import CAMERA, CAMERA_SHA

        path = verified(manifest, checksum)
        saved = json.loads(path.read_bytes())
        if saved["format"] != "equisymbol.phrase.v1" or saved["eye"] != CAMERA_SHA:
            raise ValueError("Incorrect manifest or pen camera")
        verified(CAMERA, CAMERA_SHA)
        table = saved["files"]
        if set(table) != {"phrases", "reader", "pen", "projection", "vision", "table"}:
            raise ValueError("Incomplete phrase system")
        parts = {}
        for k, info in table.items():
            file = path.parent / info["path"]
            if file.stat().st_size != info["bytes"]:
                raise ValueError("Incorrect asset size")
            parts[k] = (file, info["sha256"])
        for k, info in saved["alphabet"].items():
            file = verified(k, info["sha256"])
            if file.stat().st_size != info["bytes"]:
                raise ValueError("Incorrect printed glyph table")
        result = cls.assemble(**parts, device=device, capture=capture)
        if result.inventory()["parameters"] != saved["parameters"]:
            raise ValueError("Incompatible reader size")
        return result

    def open(self, source):
        """Read the page once before any questions, preserving raw and editable views."""
        from .phrases import open_page

        return open_page(self, source)

    def inventory(self):
        modules = dict(
            eye=self.language.writer.writer.camera,
            pen=self.language.writer.writer.model,
            spelling=self.language.writer.readout.net,
            projection=self.projector,
            lines=self.eye,
            reader=self.reader,
        )
        params = []
        counts = {}
        for key, model in modules.items():
            params.extend(model.parameters())
            counts[key] = sum(t.numel() for t in model.parameters())
            if model.training:
                raise ValueError("Training layers in a deployed model")
        if len({p.data_ptr() for p in params}) != len(params) or any(
            p.requires_grad or p.device != self.device for p in params
        ):
            raise ValueError("Duplicated or nonfrozen tensor")
        voc = self.reader.inventory()
        if counts["reader"] != voc["floating"]:
            raise ValueError("Reader count discrepancy")
        weight = sum(counts.values())
        lex = self.attention.lexicon
        marks = sum(1 for row in lex.nodes if row[3])
        return dict(
            groups=counts,
            floating=weight,
            assignments=voc["assignments"],
            parameters=weight + voc["assignments"],
            total=weight + voc["assignments"],
            shape_types=len(self.shapes),
            prefixes=len(lex.nodes) - 1,
            lexical_keys=marks,
            stored_scores=len(lex.scores),
            auxiliary_bytes=self.aux_bytes,
            parameter_bytes=sum(t.numel() * t.element_size() for t in params) + voc["assignments"],
        )

    def _key(self, g):
        return self.shapes.get(sha256(g.rgba).hexdigest(), 0) if g.width == g.height == 32 else 0

    def _question(self, question):
        labels = np.asarray(
            [self.known.get(visual_cache.identity(g), -1) for g in question.cells], dtype=np.int32
        )
        ix = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        query = ix.clamp_min(0)
        rows = self.embeddings.index_select(0, query)
        unknown = np.flatnonzero(labels < 0)
        if len(unknown):
            fresh = optical(self.language.writer.writer.camera, [question.cells[i] for i in unknown])
            rows[torch.as_tensor(unknown, device=self.device)] = fresh.to(self.device)
        return labels, query, ix >= 0, rows

    @torch.inference_mode()
    def observe(self, question, source, *, controls=False):
        """Use the complete image. Keep the field even if outside the reading budget."""
        data = super().observe(question, source, controls=True)
        if data.head is None:
            return Observed(data.field, data.question, None, None, None, None)
        question_keys = np.fromiter(
            map(self._key, data.question.cells), dtype=np.uint16, count=len(data.question)
        )
        keys = np.concatenate((question_keys, self.rank[data.field.choices]))
        return Observed(data.field, data.question, data.head, data.point, data.expected, keys)

    @torch.inference_mode()
    def separated(self, question, source):
        """Direct access to the same language layers from arbitrary pictured streams."""
        q = self.model.prepare(question).working.visual
        scene = self.language.prepare(source)
        page = scene.working.visual
        if not len(q) or not len(page) or len(q) + len(page) > LIMIT:
            raise ValueError("Expected a question and passage fitting 960 positions")
        cells = q.cells + page.cells
        rows, _ = self.cache.lookup(self.language.writer.writer.camera, cells)
        rows = rows.to(self.device)
        distinct = {}
        ids = np.fromiter(
            (distinct.setdefault(visual_cache.identity(g), len(distinct)) for g in cells), np.int32
        )
        u, v = ids[: len(q)], ids[len(q) :]
        structure = expected(u, (u[:, None] == v[None, :]).astype("f4"))
        key = np.fromiter(map(self._key, cells), dtype=np.uint16)
        home = _Fixed(scene.original.visual.strip_labels(), page.strip_labels())
        return Observed(home, q, rows[: len(q)], rows[len(q) :], structure, key)

    def read(self, question, source, *, erase=False):
        from .reading_session import _frame_or_image

        photo = isinstance(source, Image.Image) or (
            isinstance(source, bytes) and not source.startswith((b"<", b"eqglyph\x01"))
        )
        view = _frame_or_image(source) if photo else source
        if photo and not isinstance(view, Folio):
            report = self.observe(question, view)
        else:
            report = self.separated(question, view)
        return report.answer(self.attention, erase=erase)
