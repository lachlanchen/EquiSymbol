"""Train a pair reader on page images or visual streams and labelled questions."""

from __future__ import annotations
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import save as serialize

from . import binding, ink, paired_learning as teach, point, relation, regions, train
from .language import Input
from .paired import Reader
from .paper import BookInput
from .records import Media
from .spacing import SpacedInput

CAMERAS = ("phase", "rate", "adjusted-phase", "adjusted-rate")


def camera(name):
    if name not in CAMERAS:
        raise ValueError("Unknown automatic camera")
    cls = SpacedInput if name.startswith("adjusted-") else BookInput
    return cls(press="trained", view=name.split("-")[-1])


def label(x):
    if x is None or x == "absent":
        return x
    if isinstance(x, dict) and set(x) == {"interval"}:
        z = x["interval"]
        if (
            isinstance(z, list)
            and len(z) == 2
            and all(isinstance(k, int) and not isinstance(k, bool) for k in z)
        ):
            return teach.Address(*z)
    if isinstance(x, dict) and set(x) == {"box"}:
        z = x["box"]
        if (
            isinstance(z, list)
            and len(z) == 4
            and all(isinstance(k, (float, int)) and not isinstance(k, bool) for k in z)
        ):
            return teach.Region(tuple(regions.rectangle(z)))
    raise ValueError("Expected null, absent, an interval or a box")


def parse(row, base, sensor, press):
    if not isinstance(row, dict) or set(row) != {"page", "questions"}:
        raise ValueError("Supply page and questions")
    questions = row["questions"]
    if not (isinstance(questions, list) and 1 <= len(questions) <= 1024):
        raise ValueError("Supply 1 to 1024 questions")
    page = Media(sensor, root=base).field(row["page"])
    prompts = Media(press, root=base)

    def example(ask):
        if not (isinstance(ask, dict) and "ask" in ask and set(ask) <= {"ask", "first", "second"}):
            raise ValueError("Each question has ask and optional first and second answers")
        return teach.Example(
            prompts.field(ask["ask"]), label(ask.get("first")), label(ask.get("second"))
        )

    return teach.prepare(page, [example(ask) for ask in questions], keys=press)[0]


def course(source, cam, batch, device):
    stats = Counter()
    pages = []
    sensor, press = camera(cam), Input("trained")
    raw = []
    with source.open("rb") as f:
        while line := f.readline((1 << 22) + 1):
            if len(line) > 1 << 22:
                raise ValueError("Page record too long")
            row = json.loads(line)
            x = parse(row, source.parent, sensor, press)
            arrays = (x.page, x.lines, x.prompts, x.sizes, x.labels)
            if np.any((x.labels == -1).all(-1)):
                raise ValueError(
                    f"Page {len(pages)+1} has an entirely unlabelled question. Check the image and intervals."
                )
            raw.append(
                [
                    train.digest(line),
                    *[[a.dtype.str, a.shape, train.digest(a.tobytes())] for a in arrays],
                ]
            )
            count = len(x.labels)
            stats.update(
                pages=1,
                cells=len(x.page),
                questions=count,
                positives=int((x.labels >= 0).sum()),
                unknown=int((x.labels == -1).sum()),
                absent=int((x.labels == -2).sum()),
                bytes=sum(a.nbytes for a in arrays),
                updates=math.ceil(count / batch),
            )
            if stats["bytes"] > 1 << 30:
                raise ValueError("Use courses of at most 1 GiB of measured inputs")
            pages.append(x.load(device))
    if not pages:
        raise ValueError("No examples")
    return pages, dict(**stats, sha256=train.digest(train.encode(raw)))


def epoch(pages, batch, seed):
    gen = np.random.default_rng(seed)
    for i in gen.permutation(len(pages)):
        section = pages[int(i)]
        ids = gen.permutation(section.labels.shape[1])
        for k in range(0, len(ids), batch):
            yield section, ids[k : k + batch]


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("data", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--camera", choices=CAMERAS, default="phase")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--independent", action="store_true")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--every", type=int, default=500)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--until", type=int)
    p.add_argument("--resume")
    p.add_argument("--weights", type=Path)
    p.add_argument("--sha256")
    return p


class Engine:
    def __init__(self, opts):
        self.device = torch.device(opts.device)
        if opts.weights:
            self.net = Reader.load(opts.weights, opts.sha256, device=self.device).model.train()
        else:
            self.net = relation.Relation().to(self.device)
        self.optimizer = teach.optimizer(self.net)
        self.steps = 0
        self.rng = torch.Generator().manual_seed(opts.seed)

    def export(self, *, prediction):
        if prediction:
            raise ValueError("No auxiliary state in a pair reader")
        return serialize({k: v.detach().cpu().contiguous() for k, v in self.net.state_dict().items()})


def run(opts):
    import cv2

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if not (
        1 <= opts.epochs <= 100000 and 1 <= opts.batch <= 8 and opts.every > 0 and 0 <= opts.seed < 2**63
    ):
        raise ValueError("Invalid course size or seed")
    if bool(opts.weights) != bool(opts.sha256):
        raise ValueError("Supply both weights and their digest")
    if opts.device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise ValueError("This training path needs CUDA BF16")
    folder = opts.output
    if folder.is_symlink() or (not opts.resume and folder.exists()):
        raise FileExistsError("Use an unused output path")
    torch.manual_seed(opts.seed)
    pages, manifest = course(opts.data, opts.camera, opts.batch, opts.device)
    engine = Engine(opts)
    total = manifest["updates"] * opts.epochs
    code = {
        mod.__name__: train.digest(Path(mod.__file__).read_bytes())
        for mod in (train, relation, point, binding, ink, teach, regions)
    }
    code["runner"] = train.digest(Path(__file__).read_bytes())
    config = dict(
        corpus=manifest,
        steps=total,
        epochs=opts.epochs,
        batch=opts.batch,
        device=opts.device,
        camera=opts.camera,
        seed=opts.seed,
        coefficient=0,
        initial=train.digest(engine.export(prediction=False)),
        code=code,
        torch=str(torch.__version__),
        numpy=np.__version__,
        together=not opts.independent,
    )
    until = opts.until if opts.until is not None else total
    prev = None
    start = perf_counter()
    if opts.resume:
        prev = train.resume(folder, engine, config, opts.resume)
        start -= prev["seconds"]
    if not engine.steps < until <= total:
        raise ValueError("Invalid stopping update")
    if not prev:
        folder.mkdir(parents=True)
    for period in range(engine.steps // manifest["updates"], opts.epochs):
        for j, (page, ix) in enumerate(epoch(pages, opts.batch, opts.seed + period), 1):
            index = period * manifest["updates"] + j
            if index <= engine.steps:
                continue
            checkpoint = index % opts.every == 0 or index == until
            values = teach.step(
                engine.net,
                engine.optimizer,
                page.take(ix),
                index,
                total,
                together=config["together"],
                report=checkpoint,
            )
            engine.steps = index
            if checkpoint:
                loss, norm, *counts = values.tolist()
                if not math.isfinite(loss):
                    raise ValueError("Nonfinite training")
                prev = train.save(
                    folder,
                    engine,
                    config,
                    dict(updates=index),
                    dict(loss=loss, norm=norm, correct_total=counts),
                    perf_counter() - start,
                    prev,
                )
            if index == until:
                return prev


def main():
    run(parser().parse_args())


if __name__ == "__main__":
    main()
