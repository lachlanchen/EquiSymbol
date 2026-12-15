"""Train a visual student from JSONL. A view contains question, source and optional [start, stop] spans.

Use --until to pause at an update and --resume with the printed status digest to continue.
To begin a new course on another dataset, supply --weights plus --sha256 from a previous export.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np
import torch

from .language import Input
from .learn import Learner, model
from .views import Pair
from .weights import read_file, split


def digest(raw):
    return sha256(raw).hexdigest()


def encode(x):
    return (
        json.dumps(
            x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
        + b"\n"
    )


def publish(file, raw):
    with NamedTemporaryFile(dir=file.parent, delete=False) as f:
        path = Path(f.name)
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path, file)
    return digest(raw)


def visual(row):
    def facts(v):
        return None if v is None else (v.question.fingerprint, v.source.fingerprint, v.answers, v.blank)

    return digest(encode([row.id, facts(row.first), facts(row.other), row.ends]))


@dataclass(frozen=True)
class Line:
    offset: int
    count: int
    raw: str
    ink: str


class Course:
    """An ordered manifest. Re-read examples on demand and bind their actual measured pixels."""

    def __init__(self, file, press, *, supervised=False):
        self.file = Path(file).resolve(strict=True)
        self.layer = Input(press)
        self.index = []
        keys = set()
        digestor = sha256()
        self.totals = dict(rows=0, views=0, groups=0, labels=0, glyphs=0, unequal=0)
        with self.file.open("rb") as f:
            while True:
                pos = f.tell()
                b = f.readline(1 + 2**21)
                if not b:
                    break
                if len(b) > 2**21:
                    raise ValueError("Record exceeds 2 MiB")
                try:
                    row = self._parse(b)
                except (OSError, ValueError, TypeError) as e:
                    raise ValueError(f"Invalid training line {len(keys)+1}: {e}") from e
                if row.id in keys:
                    raise ValueError("Duplicate training id")
                keys.add(row.id)
                group = [v for v in (row.first, row.other) if v is not None]
                if supervised and not any(v.answers for v in group):
                    raise ValueError("The selected baseline requires labelled records")
                self.totals["rows"] += 1
                self.totals["views"] += len(group)
                self.totals["groups"] += len(row.links)
                self.totals["labels"] += sum(bool(v.answers) for v in group)
                self.totals["glyphs"] += sum(len(v.source) + len(v.question) for v in group)
                self.totals["unequal"] += int(len({len(v.source) for v in group}) > 1)
                key = visual(row)
                self.index.append(Line(pos, len(b), digest(b), key))
                digestor.update(bytes.fromhex(digest(b)))
                digestor.update(bytes.fromhex(key))
        if not keys:
            raise ValueError("Empty training file")
        self.sha = digestor.hexdigest()

    def _parse(self, b):
        return Pair.read(json.loads(b), root=self.file.parent, layer=self.layer)

    def __len__(self):
        return len(self.index)

    def get(self, index):
        key = self.index[index]
        with self.file.open("rb") as f:
            f.seek(key.offset)
            b = f.read(key.count)
        if digest(b) != key.raw:
            raise ValueError("Training record changed")
        row = self._parse(b)
        if visual(row) != key.ink:
            raise ValueError("Input pictures changed")
        return row

    def epoch(self, batch, seed, epoch, skip=0):
        indices = np.random.Generator(np.random.PCG64([seed, epoch])).permutation(len(self))
        for i in range(skip * batch, len(indices), batch):
            yield [self.get(j) for j in indices[i : i + batch]]


def parser():
    p = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("data", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--press", choices=("shape", "trained"), default="shape")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--init", choices=("scratch", "original", "more", "together"))
    p.add_argument("--weights", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--block", type=int, default=8)
    p.add_argument("--objective", choices=("whole", "effect", "same", "detached"), default="effect")
    p.add_argument("--seed", type=int, default=604107)
    p.add_argument("--coefficient", type=float, default=2.0)
    p.add_argument("--rate", type=float, default=1e-4)
    p.add_argument("--every", type=int, default=128)
    p.add_argument("--until", type=int)
    p.add_argument("--resume")
    return p


def implementation():
    """Identify the learning algorithm and visual architecture, independent of working directory."""
    base = Path(__file__).resolve().parent.parent
    code = (
        "ilm/train",
        "ilm/learn",
        "ilm/views",
        "ilm/records",
        "ilm/prediction",
        "ilm/language",
        "ilm/weights",
        "stream_glance",
        "stream_glance_reader",
        "stream_image_pointer",
        "stream_visual_encoder",
        "stream_visual_quotation",
        "stream_attention_transfer",
    )
    return {src: digest((base / f"{src}.py").read_bytes()) for src in code}


def begin(opts, course):
    if bool(opts.weights) != bool(opts.sha256) or (opts.init and opts.weights):
        raise ValueError("Use --weights and --sha256 together, or just --init")
    net = model(
        "scratch" if opts.weights else (opts.init or "together"), device=opts.device, seed=opts.seed
    )
    if opts.weights:
        student, head = split(read_file(opts.weights, opts.sha256))
        for module in (net.reader, net.target):
            module.load_state_dict({k: torch.from_numpy(v) for k, v in student.items()}, strict=True)
        if head:
            net.head.load_state_dict({k: torch.from_numpy(v) for k, v in head.items()}, strict=True)
    runner = Learner(net, rate=opts.rate, seed=opts.seed)
    config = dict(
        data=course.sha,
        version=1,
        initial=opts.sha256 or opts.init or "together",
        start_sha256=digest(runner.export(prediction=True)),
        code=implementation(),
        numpy=np.__version__,
        device=opts.device,
        torch=str(torch.__version__),
        press=opts.press,
        batch=opts.batch,
        seed=opts.seed,
        block=opts.block,
        kind=opts.objective,
        coefficient=opts.coefficient,
        rate=opts.rate,
        epochs=opts.epochs,
        corpus=course.totals,
        steps=math.ceil(len(course) / opts.batch) * opts.epochs,
    )
    return runner, config


def resume(folder, trainer, config, pin):
    f = (folder / "status.json").read_bytes()
    if digest(f) != pin:
        raise ValueError("Use the last status SHA-256")
    doc = json.loads(f)
    if doc["complete"] or doc["config"] != config or not 0 < doc["step"] < config["steps"]:
        raise ValueError("Changed course or terminal model")
    raw = (folder / f'step-{doc["step"]}.pt').read_bytes()
    if digest(raw) != doc["checkpoint"]:
        raise ValueError("Damaged checkpoint")
    state = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    if state["config"] != config or state["step"] != doc["step"]:
        raise ValueError("Checkpoint has another schedule")
    trainer.net.load_state_dict(state["model"], strict=True)
    trainer.optimizer.load_state_dict(state["optimizer"])
    trainer.steps = state["step"]
    trainer.rng.set_state(state["mask"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
    return doc


def save(folder, trainer, config, total, stats, last, prior):
    step = trainer.steps
    doc = dict(
        config=config,
        complete=step == config["steps"],
        summary=total,
        step=step,
        checkpoint=None,
        weights=None,
        last=stats,
        seconds=last,
    )
    if doc["complete"]:
        doc["weights"] = publish(
            folder / "reader.safetensors", trainer.export(prediction=bool(config["coefficient"]))
        )
    else:
        buf = BytesIO()
        torch.save(
            dict(
                step=step,
                config=config,
                model=trainer.net.state_dict(),
                optimizer=trainer.optimizer.state_dict(),
                cpu=torch.get_rng_state(),
                mask=trainer.rng.get_state(),
                cuda=torch.cuda.get_rng_state() if trainer.device.type == "cuda" else None,
            ),
            buf,
        )
        doc["checkpoint"] = publish(folder / f"step-{step}.pt", buf.getvalue())
    checksum = publish(folder / "status.json", encode(doc))
    if prior and prior["step"] != step:
        path = folder / f'step-{prior["step"]}.pt'
        if not path.is_symlink() and path.exists() and digest(path.read_bytes()) == prior["checkpoint"]:
            path.unlink()
    print(
        json.dumps(
            dict(
                step=step,
                of=config["steps"],
                resume=None if doc["complete"] else checksum,
                status=checksum,
                weights=doc["weights"],
                loss=stats["loss"],
                seconds=last,
            )
        ),
        flush=True,
    )
    return doc


def run(opts):
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if (
        not 1 <= opts.batch <= 16
        or not 1 <= opts.epochs <= 100000
        or not 1 <= opts.block <= 960
        or not 0 <= opts.seed < 2**63
        or opts.every <= 0
    ):
        raise ValueError("Invalid training size or seed")
    if not 0 <= opts.coefficient <= 1000 or not 0 < opts.rate <= 1:
        raise ValueError("Invalid learning coefficients")
    if opts.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise ValueError("The CUDA path requires a device supporting bfloat16")
    folder = opts.output
    if not opts.resume and (folder.exists() or folder.is_symlink()):
        raise FileExistsError("Use a fresh output directory")
    torch.manual_seed(opts.seed)
    course = Course(
        opts.data, opts.press, supervised=not opts.coefficient or opts.objective == "detached"
    )
    engine, config = begin(opts, course)
    until = config["steps"] if opts.until is None else opts.until
    if not 1 <= until <= config["steps"]:
        raise ValueError("Choose a valid stopping update")
    previous = None
    total = dict(examples=0, answers=0, correct=0, hidden=0)
    before = 0.0
    if opts.resume:
        previous = resume(folder, engine, config, opts.resume)
        before = previous["seconds"]
        total = dict(previous["summary"])
        if engine.steps >= until:
            raise ValueError("The requested update is already complete")
    else:
        folder.mkdir(exist_ok=False, parents=True)
    t = time.perf_counter()
    first, skip = divmod(engine.steps, math.ceil(len(course) / opts.batch))
    for epoch in range(first, opts.epochs):
        for views in course.epoch(opts.batch, opts.seed, epoch, skip):
            stats = engine.step(
                engine.prepare(views),
                kind=opts.objective,
                coefficient=opts.coefficient,
                block=opts.block,
            )
            for key in total:
                total[key] += stats[key]
            if engine.steps % opts.every == 0 or engine.steps == until:
                previous = save(
                    folder,
                    engine,
                    config,
                    dict(total),
                    stats,
                    before + time.perf_counter() - t,
                    previous,
                )
            if engine.steps == until:
                return previous
        skip = 0
    raise ArithmeticError("Incomplete course")


def main():
    p = parser()
    try:
        run(p.parse_args())
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
