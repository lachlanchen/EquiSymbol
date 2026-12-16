"""Serve a locally verified VisualLanguage release at /visual in the existing Studio.

Run with the same options as radial.stream_library_desk. For an external model,
set EQUISYMBOL_VISUAL_DIRECTORY and EQUISYMBOL_VISUAL_CHECKSUM in the process
environment. Neither path nor model selection comes from a browser request.
"""

from __future__ import annotations

from functools import cached_property
from math import exp
import os
from time import perf_counter

import orjson
import torch

from equisymbol.visual_language import VisualLanguage
from . import stream_library_desk as ui

ACTION = "visual"
LIMIT = 128


def reading(posterior):
    """Keep the original pixels and make the optional spelling explicit."""
    estimate = posterior.map()
    return dict(
        cells=posterior.project().cells,
        digits=estimate.digits,
        probability=[exp(x) for x in estimate.logp],
        threshold=0.8,
    )


def _input(pipe, raw, speak, inspect):
    if raw is None:
        return None, None
    pages = []
    scene = ui.stage(pipe, raw, pages)
    if not len(scene):
        raise ValueError("No glyphs found. Try a clearer line or a single mark.")
    field = ui.field(scene, pages, speak=speak)
    if speak and inspect:
        field["reading"] = reading(pipe.posterior(scene.working.visual))
    return scene, field


def _validate(obj):
    if (
        not isinstance(obj, dict)
        or set(obj) - {"op", "bundle", "task", "question", "source", "sites", "limit", "anonymous"}
        or obj.get("op") != ACTION
    ):
        raise ValueError("Invalid visual request")
    task = obj.get("task")
    if task not in ("prepare", "read", "complete", "write"):
        raise ValueError("Select a visual operation")
    anonymous = obj.get("anonymous", False)
    limit = obj.get("limit", 96)
    if (
        not isinstance(anonymous, bool)
        or not isinstance(limit, int)
        or isinstance(limit, bool)
        or not 1 <= limit <= LIMIT
    ):
        raise ValueError("Use an action limit of 1 to 128")
    if obj.get("source") is None and task in ("read", "complete"):
        raise ValueError("This operation requires a source")
    if obj.get("question") is None and (task in ("read", "write") or obj.get("source") is None):
        raise ValueError("Add a question or an instruction")
    sites = obj.get("sites")
    if task == "complete":
        if (
            not isinstance(sites, list)
            or not 1 <= len(sites) <= 16
            or not all(
                isinstance(i, int) and not isinstance(i, bool) and 0 <= i < ui.MAX_CELLS for i in sites
            )
            or len(set(sites)) != len(sites)
        ):
            raise ValueError("Choose 1 to 16 distinct positions")
    elif sites is not None:
        raise ValueError("Only completion uses hidden positions")
    return task, anonymous, limit, sites


class VisualWorkbench:
    def __init__(self, model):
        self.model = model
        self.inventory = model.inventory()

    @classmethod
    def local(cls):
        directory = os.getenv("EQUISYMBOL_VISUAL_DIRECTORY")
        checksum = os.getenv("EQUISYMBOL_VISUAL_CHECKSUM")
        if bool(directory) != bool(checksum):
            raise ValueError("Provide both visual model settings at server startup")
        return cls(VisualLanguage.pretrained(directory=directory, checksum=checksum, device="cpu"))

    @torch.inference_mode()
    def request(self, obj):
        task, anonymous, limit, sites = _validate(obj)
        start = perf_counter()
        speak = not anonymous
        model = self.model
        q, question = _input(model, obj.get("question"), speak, task == "prepare")
        p, source = _input(model, obj.get("source"), speak, task == "prepare")
        out = dict(
            event=ACTION,
            task=task,
            anonymous=anonymous,
            model=self.inventory,
            question=question,
            source=source,
        )
        if task == "complete":
            result = (
                model.complete(p, sites, pictures_only=anonymous)
                if q is None
                else model.inspect(q, p, sites, pictures_only=anonymous)
            )
            answer = ui.display(result.visual)
            answer.update(stop="filled", sites=result.sites)
            if speak:
                answer["reading"] = reading(result.spelling)
            out.update(answer=answer, filled=ui.display(result.filled))
        elif task in ("read", "write"):
            if task == "read":
                response = model.read(q, p)
                out.update(
                    score=response.reply.score,
                    scale="probability" if len(q) + len(p) <= 960 else "aligned-logit",
                )
            else:
                response = model.write(q, p, maximum=limit, pictures_only=anonymous)
            out.update(ui.emitted(response, speak=speak))
            if speak and len(response.visual):
                out["answer"]["reading"] = reading(model.posterior(response.visual))
        out["seconds"] = perf_counter() - start
        return out


class Studio(ui.Extended):
    @cached_property
    def visual(self):
        return VisualWorkbench.local()

    def handle(self, obj, send):
        if obj.get("op") != ACTION:
            return super().handle(obj, send)
        _validate(obj)
        with self.agent.guard:
            response = self.visual.request(obj)
            send(orjson.loads(orjson.dumps(response, option=orjson.OPT_SERIALIZE_NUMPY)))


def install():
    ui.install()
    base = ui.current.base
    for ext, mime in ((".html", "text/html"), (".css", "text/css"), (".js", "text/javascript")):
        path = "/visual" + ("" if ext == ".html" else ext)
        base.UI[path] = (mime + "; charset=utf-8", base.FOLDER / ("visual" + ext))
    base.Desk = Studio


if __name__ == "__main__":
    install()
    ui.current.base.main()
