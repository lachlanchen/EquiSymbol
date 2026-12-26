"""Ask the frozen Ink reader using decoded EQG marks as the sole image path."""

from contextlib import contextmanager
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from equisymbol.visual_dialogue import fragment_page as f, ink, prompt, surface
from research.ink_prediction import emit, fit, learner
from research.page_search import write as original
from research.positioned.write import position_digest
from research.reading_field import study as device
from research.reading_rotation import study as rotation
from research.visual_dialogue import common as c, prepare
from . import pack, study as s

MODE = original.MODE
VIEWS = f.VIEWS


def summarize(value, rgb):
    return dict(
        rgb=rgb,
        n=value.length,
        grid=list(value.grid),
        tensor=c.digest(value.values.contiguous().view(torch.uint8).numpy().tobytes()),
    )


class Requests:
    def __init__(self, view, archive, cache, proc):
        self.turns = []
        self.planes = {}
        self.spelling = []
        self.asks = []
        self.images = []
        held = {}
        for i, case in enumerate(c.roster(s.PANEL)):
            if case["task"] not in ("reading", "book"):
                continue
            page, question = case["page_rgb"], case["question_rgb"]
            for h, v, maximum in (
                (page, view, prompt.PAGE),
                (question, "complete", prompt.ASK),
            ):
                if (h, v, maximum) in held:
                    continue
                stream = pack.readpack(archive, h)
                im = stream.render(v)
                rgb = ink.visual_hash(im)
                if v == "complete":
                    assert rgb == h
                key = (rgb, maximum)
                if key not in self.planes:
                    self.planes[key] = prompt.Plane.prepare(proc, im, maximum)
                held[h, v, maximum] = summarize(self.planes[key], rgb)
            a = held[page, view, prompt.PAGE]
            b = held[question, "complete", prompt.ASK]
            ids = prompt.script(
                proc.tokenizer, prompt.roles(None, True, True), [a["n"], b["n"]]
            )
            shape = dict(ids=list(ids), planes=[a, b])
            verify = cache.turns[i]
            assert case["id"] == verify["id"] and case["task"] == verify["task"]
            before = cache.prompt(verify["variants"][MODE])
            now = self.prompt(shape)
            assert b == summarize(before.planes[1], question)
            if view != "strip":
                assert now.ids == before.ids and [p.grid for p in now.planes] == [
                    p.grid for p in before.planes
                ]
            if view == "complete":
                assert a == summarize(before.planes[0], page)
            self.asks.append(b["tensor"])
            self.images.append(a["rgb"])
            self.spelling.append(c.digest(c.orjson.dumps(shape["ids"])))
            self.turns.append(
                dict(
                    row=len(self.turns),
                    id=case["id"],
                    task=case["task"],
                    variants={MODE: shape},
                    original=i,
                )
            )
        assert len(self.turns) == 640

    def prompt(self, shape):
        img, ask = shape["planes"]
        return prompt.Prompt(
            tuple(shape["ids"]),
            (self.planes[img["rgb"], prompt.PAGE], self.planes[ask["rgb"], prompt.ASK]),
        )


def digest(seq):
    return c.digest(c.orjson.dumps(seq, option=c.orjson.OPT_SORT_KEYS))


def fingerprints(net, requests, groups):
    summary = dict(
        questions=digest(requests.asks),
        ids=digest(requests.spelling),
        pictures=digest(requests.images),
    )
    if net is not None:
        blocks = []
        for group in groups:
            queries = [
                requests.prompt(requests.turns[t.i]["variants"][t.key]) for t in group
            ]
            blocks.append(position_digest(net.model, queries))
        summary["positions"] = digest(blocks)
    return summary


def stamp(source, view):
    assert view in VIEWS
    return digest([source, view, original.INK, s.PLAN])


@contextmanager
def bundle(pin):
    _, _, archive = pack.release(pin)
    with ZipFile(archive) as z, prepare.Planes("panel", s.old.REPLAY) as cache:
        yield z, cache


def main(pin):
    t = s.begin("write", True)
    assert not s.WRITING.exists()
    rotation_record = rotation.read("recount", s.INK)
    assert rotation_record["passed"] and rotation_record["distinct"] == 66355
    raw = s.old.read("fit-ink", original.INK)
    c.check(fit.trained("ink"), raw["weights"])
    bindings = s.read("pack", pin)["bindings"] | s.bind(
        s.path("pack"),
        s.R / "write.py",
        s.old.path("fit-ink"),
        fit.trained("ink"),
        s.old.R / "emit.py",
        s.old.R / "learner.py",
        c.M / "ink_writer.py",
        c.M / "surface.py",
        c.M / "prompt.py",
        c.R / "responses.py",
        "research/positioned/write.py",
        "research/question_contrast/project.py",
        rotation.path("recount"),
    )
    gpu = {}
    outputs = {}
    frames = {}
    with bundle(pin) as (archive, cache), TemporaryDirectory(dir=s.W) as work:
        root = Path(work) / "replies"
        with device.restore(s.old.FOLDER, gpu) as (net, proc):
            prepare.address(proc)
            learner.classifier(net)
            surface.partner()
            update = emit.activate(net, "ink", raw)
            for view in VIEWS:
                items = Requests(view, archive, cache, proc)
                batches = original.batches(items)
                frames[view] = fingerprints(net, items, batches)
                for key in (
                    ("questions",)
                    if view == "strip"
                    else ("questions", "positions", "ids")
                ):
                    assert frames[view][key] == frames["complete"][key]
                out = root / view
                out.mkdir(parents=True)
                tag = stamp(pin, view)
                result = emit.write(out, net, update, items, batches, 0, tag)
                emit.validate(result, batches, 0, tag)
                outputs[view] = result
                print(view, result["cases"], round(result["wall_s"], 2), flush=True)
                del items
        assert sum(r["cases"] for r in outputs.values()) == 2560
        root.rename(s.WRITING)
    s.publish(
        "write",
        t,
        bindings,
        source=pin,
        gpu=gpu,
        replies=outputs,
        frames=frames,
        ink=original.INK,
        recount=s.INK,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
