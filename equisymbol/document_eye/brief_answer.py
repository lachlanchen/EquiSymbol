"""A single optional task instruction with unaltered input pictures and ordinary stops."""

from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter
import torch
from equisymbol.visual_dialogue import prompt, sightline_session as speech
from . import conversation, runtime, session
from .symbol_question import select, frame, Question as Full

REQUEST = "Give only the shortest complete answer in the language of the question. Do not add an explanation, label or formatting."


def close_question(reader, question, *, symbols, camera):
    original, route, side = select(reader, question, symbols=symbols, camera=camera)
    tokenizer = reader.proc.tokenizer
    if route == "symbols":
        body = question.lexical(tokenizer)
        if body is None:
            raise ValueError("Question marks did not return exactly")
    else:
        body = prompt.SINGLE
        if side is not None:
            body += "\n" + side.lexical(tokenizer)

    def ids(line):
        return prompt.script(
            tokenizer,
            [None] * len(original.planes) + [line],
            [p.length for p in original.planes],
        )

    # Removing the instruction has to reconstruct the unmodified prompt exactly.
    if tuple(ids(body)) != tuple(original.ids):
        raise ArithmeticError("Unstable visual input")
    target = prompt.Prompt(ids(body + "\n" + REQUEST), original.planes)
    return target, route, side


def signature(sequence):
    return sha256(
        json.dumps(list(sequence), separators=(",", ":")).encode("ascii")
    ).hexdigest()


class Question(Full):
    """Request a short answer. The model chooses every mark and when to stop."""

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
                    target, route, side = close_question(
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
                mode="short",
                instruction=REQUEST,
                prompt_sha256=signature(target.ids),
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
