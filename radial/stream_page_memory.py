"""Read a page once, carry its optical state to later questions.

Only a random authenticator and the immutable model live on the server.
This object has no per-request history. A client can retain, replace or
delete its page and its separate state. The .eqg is always authoritative.
"""

from __future__ import annotations

import hmac
import secrets
from struct import Struct
import numpy as np
import torch

from .stream_neighbor import ACTIONS, CHANNELS, pack, packet
from .stream_page_writer import Folio, Replay, PageAnswer, measure, optical, evidence, realize

FORMAT = b"EQO1"
HEADER = Struct("<4s32sH")
TAG = 32
ROW = 1 + 4 * CHANNELS


def unique(folio):
    """Same first-appearance order as the address channel, including alpha."""
    by_ink = {}
    for g in folio.cells:
        by_ink.setdefault((g.width, g.height, g.rgba), g.anonymous())
    return Folio(tuple(by_ink.values()))


class Authenticator:
    def __init__(self):
        self._key = secrets.token_bytes(TAG)

    def seal(self, source, ink, features):
        n = len(ink)
        if (
            not 1 <= n <= 1024
            or features.shape != (n, CHANNELS)
            or features.dtype != torch.float32
            or not torch.isfinite(features).all()
        ):
            raise ValueError("Invalid optical state")
        header = HEADER.pack(FORMAT, bytes.fromhex(source), n)
        memory = features.detach().cpu().numpy().astype("<f4", copy=False)
        flags = bytes(map(bool, ink))
        body = header + flags + memory.tobytes()
        return hmac.digest(self._key, body, "sha256") + body

    def reopen(self, source, n, wire, device):
        size = TAG + HEADER.size + n * ROW
        if not isinstance(wire, bytes) or len(wire) != size or not 1 <= n <= 1024:
            raise ValueError("Damaged optical state")
        body = wire[TAG:]
        if not hmac.compare_digest(hmac.digest(self._key, body, "sha256"), wire[:TAG]):
            raise ValueError(
                "Please reload this page. The model session or the visual state has changed"
            )
        if HEADER.unpack_from(body) != (FORMAT, bytes.fromhex(source), n):
            raise ValueError("Page pixels or order changed. Analyze the page again")
        flags = tuple(map(bool, body[HEADER.size : HEADER.size + n]))
        features = np.frombuffer(body, dtype="<f4", offset=HEADER.size + n).reshape(n, CHANNELS)
        return flags, torch.from_numpy(features.astype(np.float32, copy=True)).to(device)


class Reuse:
    """Reuse the original camera numbers without reusing the language response."""

    def __init__(self, writer):
        self.writer = writer
        self.auth = Authenticator()

    def bank(self, page):
        if not isinstance(page, Folio) or not 0 < len(page) < self.writer.decoder.net.cfg.context:
            raise ValueError("Expected a captured page within the context limit")
        if any(self.writer.joint.known(c) is not None for c in page.cells):
            raise ValueError("Provide an untranscribed page")
        return unique(page)

    def observe(self, bank):
        src = self.writer.base
        left, ink = measure(src.reader.model, bank, src.reader.views)
        left.masked_fill_(~torch.from_numpy(ink).to(left.device)[:, None], 0)
        return tuple(map(bool, ink)), torch.cat((left, optical(src.stem, bank, left.device)), 1)

    @torch.inference_mode()
    def prepare(self, page):
        with self.writer.base.guard:
            return self.auth.seal(page.fingerprint, *self.observe(self.bank(page)))

    @torch.inference_mode()
    def __call__(self, page, question, wire, *, edit=None, notify=None, limit=ACTIONS):
        if not isinstance(question, Folio) or not 0 < len(question) <= 4096:
            raise ValueError("Use an interleaved question")
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1024:
            raise ValueError("Unknown output budget")
        w = self.writer
        with w.base.guard:
            pictures = self.bank(page)
            n = len(pictures)
            ink, vision = self.auth.reopen(page.fingerprint, n, wire, w.decoder.device)
            sample, all_images, inputs = packet(w.joint, page, question)
            if len(sample.positions) != len(page) + 1 or len(all_images) not in (n, n + 1):
                raise ValueError("Use one picture in the question")
            if all_images.cells[:n] != pictures.cells:
                raise ArithmeticError("Reordered local image bank")
            if len(sample.prompt) + limit - 1 > w.decoder.net.cfg.context:
                raise ValueError("Source, question and answer exceed the context")
            if len(all_images) > n:
                flags, v = self.observe(Folio((all_images.cells[-1],)))
                ink += flags
                vision = torch.cat((vision, v), 0)
            batch = pack([sample], vision, w.base.gate)
            trace = evidence(batch.occurrences)
            log = Replay(w.joint, all_images, notify)
            (actions,) = w.decoder.generate(
                batch, limit=limit, field=True, edit=edit, observe=log.observe, wire=log.echo
            )
            if tuple(x.action for x in log.state) != actions:
                raise RuntimeError("Feedback failed to reproduce the image choice")
            return PageAnswer(
                realize(w.joint, all_images, actions),
                all_images,
                sample.prompt,
                sample.positions,
                tuple(log.state),
                inputs,
                ink,
                False,
                edit is not None,
                trace,
                len(page),
            )
