"""Project an exact reading of anonymous question glyphs, or keep the entire view.

This one-turn reader has no reference answers, dialogue state or information
about the origin of a question. A camera suggestion is never permission to
discard a photograph. The visual control uses the same compiler and decoder
as a fresh turn in Conversation.
"""

from __future__ import annotations
from hashlib import sha256
from time import perf_counter

import torch
from equisymbol.visual_dialogue import prompt, reading, sightline_session as speech
from . import conversation, runtime, session

WIDTH = "full2560"


def tentative(camera, image):
    """Propose at most one bounded glyph stream from the original physical frame."""
    from equisymbol.turn_reader import Page

    with camera.lock, torch.inference_mode():
        field = Page(camera.system, image)
        if not field.photo or not 0 < field.n <= 256:
            return None
        found = field.observe(camera.gap).original
        stream = found.stream(0, field.n, proposed=True)
        return reading.channel(stream)


def select(reader, q, *, symbols, camera):
    """Choose a representation before seeing any response scores."""
    tokenizer = reader.proc.tokenizer
    if symbols and q.page is None:
        line = q.lexical(tokenizer)
        if line is not None:
            try:
                routed = speech.compile_request(reader, q, None, WIDTH, sight=False)
            except ValueError:
                # The complete symbol sequence may exceed the context bound.
                pass
            else:
                if routed.route != "readback" or routed.target.planes:
                    raise ArithmeticError("Ambiguous alphabet request")
                return routed.target, "symbols", None
    vision = speech.compile_request(reader, q, None, WIDTH, sight=True)
    if vision.route != "vision" or len(vision.target.planes) != 1:
        raise ArithmeticError("Expected one unaltered view")
    if symbols and q.page is not None and camera is not None:
        try:
            proposal = tentative(camera, q.picture())
            line = None if proposal is None else proposal.lexical(tokenizer)
            if line is not None:
                (picture,) = vision.target.planes
                ids = prompt.script(
                    tokenizer, [None, prompt.SINGLE + "\n" + line], [picture.length]
                )
                dual = prompt.Prompt(ids, vision.target.planes)
                return dual, "combined", proposal
        except ValueError:
            # No proposal is required for a valid original picture.
            pass
    return vision.target, "vision", None


def frame(plane):
    data = plane.values.detach().cpu().contiguous()
    return dict(
        grid=list(plane.grid),
        length=plane.length,
        shape=list(data.shape),
        dtype=str(data.dtype),
        fingerprint=sha256(data.view(torch.uint8).numpy().tobytes()).hexdigest(),
    )


class Question:
    """One question goes in. An anonymous series of decisions and a display come out."""

    def __init__(self, network, camera=None):
        if network.writer is None:
            raise ValueError("The visual writer is unavailable")
        self.network = network
        self.camera = camera

    @torch.inference_mode()
    def ask(self, source, *, symbols=True, limit=192):
        if not isinstance(symbols, bool):
            raise ValueError("Specify a question mode")
        net = self.network
        with net.lock:
            t = perf_counter()
            q = net.writer.see(session.one(source)).read()
            description = conversation.describe(q)
            seen = perf_counter()
            gate = net.writer._writers.app._gate
            with gate.turn():
                core = gate.base
                with core.lock:
                    target, route, side = select(
                        core, q, symbols=symbols, camera=self.camera
                    )
                    planes = list(map(frame, target.planes))
                    if core.net.training:
                        raise RuntimeError("Freeze the visual reader")
                    ready = perf_counter()
                    answer, cache = speech.compose(core.net, target, None, limit, None)
                    del cache
                    end = perf_counter()
            info, files = conversation.display(answer)
            files.update(conversation.source_files(q, "question"))
            suggestion = None
            if side is not None:
                files.update(conversation.source_files(side, "proposal"))
                suggestion = dict(**conversation.describe(side), text=side.spelling())
            data = dict(
                format="EquiSymbol/Question/1",
                mode="symbols",
                route=route,
                projection=symbols,
                question=description,
                proposal=suggestion,
                limit=limit,
                positions=len(target.ids),
                planes=planes,
                **info,
                sha256={k: sha256(raw).hexdigest() for k, raw in files.items()},
            )
            elapsed = perf_counter()
            data.update(
                seconds=elapsed - t,
                timing=dict(
                    eye=seen - t,
                    prepare=ready - seen,
                    writer=end - ready,
                    export=elapsed - end,
                ),
            )
            return runtime.Envelope(data, files)
