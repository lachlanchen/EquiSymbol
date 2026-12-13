"""Read glyph streams and answer with an interval of original rectangles.

Each character is a picture first. Spelling estimates can guide location but
cannot modify the pictures in the reply. Text and .eqg are convenience inputs.
Hooks for the shared language model run inside the caller's inference lock.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import RLock
import json
import numpy as np
import torch
from safetensors.torch import load_file

from . import stream_pointer_attention as context
from . import stream_pointer_vision as sight
from .stream_exchange import MAGIC, loads
from .stream_folio import Folio
from .stream_image_pointer import Page, Pointer, CELLS, INTERVAL
from .stream_selection_base import ROOT, CARD, PIN, PREFIX, asset, frozen, lexicon
from .stream_optical_words import OpticalReader
from .stream_visual_answer import output

OPTICAL = "da9bf0b51f2557ea292a766410b8b89a0c1e1efbc8811932072ee6b6a23c3d83"
FOLDER = PREFIX / "attention"


def restore(arm, receipt, device, root=ROOT):
    if arm not in context.WIDTHS:
        raise ValueError("Choose an image, native or partner pointer")
    root = Path(root).resolve()
    card = json.loads(asset(root, FOLDER / f"fit-{arm}.json", receipt).read_bytes())
    if card["version"] != "point/1" or card["arm"] != arm or card["updates"] != 13575:
        raise ValueError("Unexpected interval state")
    net = Pointer(arm)
    if net.dimensions() != card["dimensions"]:
        raise ValueError("Wrong interval shape")
    path = asset(root, card["file"], card["weights"])
    net.load_state_dict(load_file(str(path)), strict=True)
    return net.to(device).requires_grad_(False).eval()


@dataclass(frozen=True)
class Measurement:
    page: Page
    bank: torch.Tensor
    reading: tuple[tuple[str, str], ...]
    windows: tuple[int, ...]
    missing: tuple[int, ...]


def table(pairs):
    """Map positions to image identities without looking at Unicode tags."""
    distinct = {}
    cells = []
    index = []
    sizes = []
    for q, p in pairs:
        if not isinstance(q, Folio) or not isinstance(p, Folio) or not (len(q) and len(p)):
            raise ValueError("A question and a source of at least one glyph each are required")
        if len(q) + len(p) > CELLS:
            raise ValueError(f"At most {CELLS} glyphs in question and page together")
        sizes.extend((len(q), len(p)))
        for g in (*q.cells, *p.cells):
            key = (g.width, g.height, g.rgba)
            i = distinct.get(key)
            if i is None:
                cells.append(g)
                i = distinct[key] = len(cells)
            index.append(i)
    return cells, np.asarray(index, dtype=np.int32), sizes


def maps(readings, arm, net, alphabet, shape, device, verify):
    b, t = shape
    if arm == "image":
        return None, (0,) * b, ()
    counts = [0] * b
    missing = []
    live = []
    for j, (q, p) in enumerate(readings):
        try:
            counts[j] = len(context.partition(arm, alphabet, q, p))
        except ValueError as e:
            if str(e) != "Question exceeds the context window":
                raise
            missing.append(j)
        else:
            live.append(j)
    if missing and not live:
        return (
            torch.zeros((b, t, context.WIDTHS[arm]), device=device, dtype=torch.uint8),
            tuple(counts),
            tuple(missing),
        )
    z = context.evidence(arm, alphabet, net, [readings[i] for i in live], verify=verify)
    attention = torch.zeros((b, t, context.WIDTHS[arm]), device=device, dtype=torch.uint8)
    for i, m in zip(live, z, strict=True):
        if len(m) != sum(map(len, readings[i])):
            raise ValueError("Missing attention addresses")
        attention[i, : len(m)] = m
    return attention, tuple(counts), tuple(missing)


@torch.inference_mode()
def measure(pairs, eye, arm, net=None, alphabet=None, *, verify=False):
    if not 1 <= len(pairs) <= 32:
        raise ValueError("Give between one and 32 questions")
    device = eye.device
    cells, ids, sizes = table(pairs)
    bank = sight.ink_bank(eye, cells).to(device)
    observed = sight.estimate(eye, bank, ids, sizes)
    shape = (len(pairs), max(len(q) + len(p) for q, p in pairs))
    source = np.zeros(shape, dtype=np.int32)
    layout = np.zeros((*shape, sight.AUX), dtype=np.uint8)
    seen = []
    i = 0
    for j, (q, p) in enumerate(pairs):
        n = len(q)
        m = n + len(p)
        k = ids[i : i + m]
        r = observed[i : i + m]
        text = sight.spell(eye.alphabet, r)
        source[j, :m] = k
        layout[j, :m] = sight.local(k, r, text, n)
        seen.append((text[:n], text[n:]))
        i += m
    attention, windows, missing = maps(seen, arm, net, alphabet, shape, device, verify)
    rows = Page(
        torch.from_numpy(source).to(device),
        torch.from_numpy(layout).to(device),
        attention,
        torch.tensor(sizes, device=device).view(-1, 2),
    )
    return Measurement(rows, bank, tuple(seen), windows, missing)


def decisions(scores, page):
    """Prefer the earlier start then the shorter answer on a tie."""
    values, winners = scores.max(-1)
    rest = scores.scatter(1, winners[:, None], -torch.inf).amax(-1)
    normal = scores.logsumexp(-1)
    if not bool(torch.isfinite(normal).all()):
        raise FloatingPointError("No finite interval distribution")
    location = winners - page.sizes[:, 0] * INTERVAL
    raw = torch.stack((location.float(), (values - normal).exp(), (rest - normal).exp()), -1)
    return [
        (int(where), float(p), float(other) if other > 0 else None) for where, p, other in raw.tolist()
    ]


class Reader:
    def __init__(self, joint, eye, layer, net=None, alphabet=None):
        self.joint = joint
        self.eye = eye
        self.layer = layer
        self.arm = layer.arm
        self.net = net
        self.alphabet = alphabet
        self.lock = RLock()
        if layer.training or next(layer.parameters()).device != eye.device:
            raise ValueError("Attach the frozen pointer on the reading device")
        if layer.width:
            if (
                net is None
                or net.training
                or next(net.parameters()).device != eye.device
                or alphabet is None
            ):
                raise ValueError("Missing frozen language features")
        elif net is not None or alphabet is not None:
            raise ValueError("The image arm expects no language model")

    @classmethod
    def load(cls, arm, receipt, *, device="cpu", root=ROOT, shared=None, partner=None, eye=None):
        root = Path(root).resolve()
        _, joint = lexicon(root)
        layer = restore(arm, receipt, device, root)
        if eye is None:
            eye = OpticalReader.load(OPTICAL, device=device, root=root)
        if arm == "image":
            return cls(joint, eye, layer)
        if arm == "native":
            if shared is None:
                net, _ = frozen(device, root)
            else:
                agent, card = shared
                if (
                    card != json.loads(asset(root, CARD, PIN).read_bytes())
                    or agent.mode != "dialogue"
                    or agent.basis != "direct"
                ):
                    raise ValueError("Use the measured native state")
                net = agent.model.language
            result = cls(joint, eye, layer, net, joint.alphabet)
            if shared is not None:
                result.lock = agent.guard
            return result
        if partner is None:
            from .stream_partner import Partner

            partner = Partner.load(joint.alphabet.spelling.tiles, device=device)
        if partner.basis != "direct":
            raise ValueError("Use the measured partner state")
        result = cls(joint, eye, layer, partner.net.model.language_model, partner.channel.alphabet)
        result.lock = partner.guard
        return result

    def receive(self, value, camera=None):
        if isinstance(value, Folio):
            return value
        if isinstance(value, str):
            return self.joint.alphabet.spelling.render(value.encode())
        if isinstance(value, bytes) and value.startswith(MAGIC):
            return self.joint.read(loads(value, self.joint)).cells
        if camera is None:
            raise ValueError("Attach the camera to read an unsegmented image")
        return camera.see(value).seen.folio

    @torch.inference_mode()
    def observe(self, pairs, *, verify=False):
        with self.lock:
            return measure(pairs, self.eye, self.arm, self.net, self.alphabet, verify=verify)

    @torch.inference_mode()
    def predict(self, pairs, *, suppress=False, observe=None, verify=False):
        features = self.observe(pairs, verify=verify)
        choices = {}
        for omit in [False, True] if suppress else [False]:
            if omit and self.arm == "image":
                raise ValueError("The control has no attention to suppress")
            z = self.layer(features.page, features.bank, suppress=omit)
            if observe is not None:
                observe(features, z, omit)
            arm = self.arm + ("-suppressed" if omit else "")
            choices[arm] = [
                None if i in features.missing else output(self.joint, p, address, prob, rival, arm)
                for i, ((_, p), (address, prob, rival)) in enumerate(
                    zip(pairs, decisions(z, features.page), strict=True)
                )
            ]
        return choices

    def select(self, question, document, *, camera=None, observe=None):
        pair = (self.receive(question, camera), self.receive(document, camera))
        result = self.predict([pair], observe=observe)[self.arm][0]
        if result is None:
            raise ValueError("Question exceeds the context window")
        return result
