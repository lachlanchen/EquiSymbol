"""Read from camera activations alone or add the word assets to the same reader.

The grid-only manifest and network have neither a phrase lexicon nor word
parameters. The camera's character classes and spelling layer remain in both.
"""

from __future__ import annotations
from copy import copy
import json

import numpy as np
import torch
from safetensors.torch import load_file

from . import visual_cache
from .alphabet_attention import QuestionInput, sequential
from .visible_language import Reader
from .phrase_execution import Execution
from .phrase_reader import Field
from .phrase_runs import Lexicon, LIMIT
from .phrase_system import System as PhraseSystem, verified, language, load_part
from .visual_moments import Bands

WIDTHS = (320, 512, 768, 960)


class GridExecution(Execution):
    """Do not even inspect the array of decoded keys, including its length."""

    @torch.inference_mode()
    def __init__(self, net, *, capture=False, blind=False):
        if net.training or any(p.requires_grad for p in net.parameters()) or hasattr(net, "predict"):
            raise ValueError("Require the exported reader")
        self.net = net
        self.device = next(net.parameters()).device
        self.blind = blind
        self.last_layout = None
        self.bytes = 0
        self.buffers = {}
        if capture:
            if self.device.type != "cuda":
                raise ValueError("Capture requires CUDA")
            with torch.cuda.device(self.device):
                current = torch.cuda.current_stream()
                lane = torch.cuda.Stream()
                lane.wait_stream(current)
                with torch.cuda.stream(lane):
                    for t in WIDTHS:
                        state = self._record(t, 1, lane)
                        self.buffers[t] = state
                        self.bytes += sum(
                            x.numel() * x.element_size() for x in (*state.inputs, state.result)
                        )
                current.wait_stream(lane)

    def _read(self, field):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            score = self.net.images(field.optics, field.layout, field.sizes)
        best = score.argmax(dim=1, keepdim=True)
        prob = (score.gather(1, best) - score.logsumexp(-1, keepdim=True)).exp()
        return torch.cat([best.float(), prob], 1).flatten()

    @torch.inference_mode()
    def __call__(self, keys, rows, details, q):
        n = len(rows)
        if (
            not 1 <= q < n <= LIMIT
            or rows.shape != (n, 384)
            or details.shape != (n, 18)
            or rows.device != self.device
        ):
            raise ValueError("Incomplete optical record")
        slots = (q + 2) // 3 + (n - q + 2) // 3 + 4
        self.last_layout = (n, slots)
        values = np.empty(2 + 18 * n, np.float32)
        values[:2] = q, n - q
        values[2:] = details.reshape(-1)
        x = torch.as_tensor(values, device=rows.device)
        sizes = x[:2].long()[None]
        layout = x[2:].view(1, n, 18)
        if self.blind:
            rows = torch.zeros_like(rows)
            layout = torch.zeros_like(layout)
        if self.buffers:
            replay = self.buffers[next(t for t in WIDTHS if t >= n)]
            data = replay.inputs
            data.optics[0, :n].copy_(rows)
            data.optics[:, n:].zero_()
            data.layout[:, :n].copy_(layout)
            data.layout[:, n:].zero_()
            data.sizes.copy_(sizes)
            replay.graph.replay()
            result = replay.result
        else:
            result = self._read(Field(sizes, sizes, rows[None], layout, sizes))
        address, prob = result.tolist()
        a, w = divmod(int(address), 96)
        if not q <= a < a + w + 1 <= n or not 0.0 < prob <= 1.00001:
            raise ArithmeticError("Invalid grid reading")
        return a - q, a + w + 1 - q, float(prob), slots


class System(PhraseSystem):
    """Ordinary and grid-only deployment from one shared checkpoint."""

    @classmethod
    @torch.inference_mode()
    def assemble(
        cls,
        *,
        reader,
        pen,
        projection,
        vision,
        table,
        device="cpu",
        capture=False,
        phrases=None,
        book=None,
    ):
        if (book is None) != (phrases is None):
            raise ValueError("The word pathway requires both assets")
        state = load_file(str(verified(*reader)))
        if any(k.startswith(("book.", "predict.")) for k in state):
            raise ValueError("Unexpected lexical or learning weights")
        device = torch.device(device)
        if book is not None:
            lexical = json.loads(verified(*phrases).read_bytes())
            trie = Lexicon(lexical["keys"], lexical["scores"])
            extension = load_file(str(verified(*book)))
            if not all(k.startswith("book.") for k in extension):
                raise ValueError("Word extension cannot alter shared layers")
            net = load_part(Reader(len(trie.scores)), state | extension)
        else:
            net = load_part(Reader(), state)
        layer, cache, front = language(pen, projection, vision, table, device)
        kwargs = dict(layer=layer, cache=cache, projection=front, capture=capture)
        if book is not None:
            result = cls(net.to(device), lexicon=trie, hashes=lexical["hashes"], **kwargs)
        else:
            result = Pictures(net.to(device), **kwargs)
        result.inventory()
        return result

    @classmethod
    def load(cls, manifest, checksum, *, device="cpu", capture=False):
        """Verify the complete inference package before allocating the reader."""
        from radial.stream_unlabelled_reader import CAMERA, CAMERA_SHA

        path = verified(manifest, checksum)
        saved = json.loads(path.read_bytes())
        if saved["format"] != "equisymbol.grid.v1" or saved["eye"] != CAMERA_SHA:
            raise ValueError("Incorrect manifest or pen camera")
        verified(CAMERA, CAMERA_SHA)
        table = saved["files"]
        required = {"reader", "pen", "projection", "vision", "table"}
        if saved["route"] == "lexical":
            required |= {"book", "phrases"}
        elif saved["route"] != "grid":
            raise ValueError("Unknown route")
        if set(table) != required:
            raise ValueError("Incomplete visual system")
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

    @torch.inference_mode()
    def grid(self, *, capture=False, blind=False):
        """Select the same optical path without copying the trained weights."""
        model = copy(self)
        model.attention = GridExecution(self.reader, capture=capture, blind=blind)
        model.aux_bytes += model.attention.bytes
        if not isinstance(self, Pictures):
            model._lexical = self.attention.lexicon
        return model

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
        lex = self._lexical if hasattr(self, "_lexical") else getattr(self.attention, "lexicon", None)
        marks = sum(1 for row in lex.nodes if row[3]) if lex is not None else 0
        return dict(
            groups=counts,
            floating=weight,
            assignments=voc["assignments"],
            parameters=weight + voc["assignments"],
            total=weight + voc["assignments"],
            shape_types=len(self.shapes),
            prefixes=len(lex.nodes) - 1 if lex is not None else 0,
            lexical_keys=marks,
            stored_scores=len(lex.scores) if lex is not None else 0,
            auxiliary_bytes=self.aux_bytes,
            parameter_bytes=sum(t.numel() * t.element_size() for t in params) + voc["assignments"],
        )


class Pictures(System):
    """Complete reader without any phrases, assignment or word lookup."""

    @torch.inference_mode()
    def __init__(self, net, *, layer, cache, projection, capture=False):
        if hasattr(net, "book"):
            raise ValueError("Only the independent optical path")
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

        self.attention = GridExecution(net, capture=capture)
        self.shapes = {}
        # The shared page container requests an integer column for all
        # paths. There is no content in this column on the optical path.
        self.rank = np.zeros(len(self.register) + 1, dtype=np.uint16)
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

    def _key(self, g):
        return 0
