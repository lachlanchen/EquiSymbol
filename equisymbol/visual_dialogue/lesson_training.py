"""Apply a collection of visual lessons to one frozen Sightline backbone.

For continued learning choose an earlier portable update as the initial state.
One invocation covers one pass. Only the small learned matrices travel with it.
"""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from equisymbol import sightline_model
from . import (
    ink_prediction,
    proper_prediction,
    lesson,
    lesson_data,
    lesson_state as state,
    network,
    prompt,
    shared_reader,
)


def integer(v):
    return isinstance(v, int) and not isinstance(v, bool)


@dataclass(frozen=True)
class Settings:
    batch: int = 16
    peak: float = 2.5e-5
    seed: int = lesson.SEED
    score: str = "affinity"

    def plan(self, count):
        if not (
            self.score in ("affinity", "power")
            and integer(self.batch)
            and 1 <= self.batch <= 4096
            and integer(self.seed)
            and 0 <= self.seed < 2**63
            and integer(count)
            and count > 0
        ):
            raise ValueError(
                "Check the scoring rule, batch size, seed and number of training examples"
            )
        steps = math.ceil(count / self.batch)
        lesson.rate(1, steps, self.peak)
        order = (
            np.random.Generator(np.random.PCG64(self.seed)).permutation(count).tolist()
        )
        return [order[i : i + self.batch] for i in range(0, count, self.batch)]


def fresh(base, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return network.Update(base.net.model)


def initial(base, start, seed):
    if start == "ink":
        delta, pin = sightline_model.restore(base, "ink")
    else:
        delta = fresh(base, seed)
        pin = None
        if start != "original":
            pin = state.restore(start, delta, base.about["revision"])["weights"]
    return delta.to(base.net.device), pin


def checks(settings, source, base, order, pin, fused):
    modules = (
        lesson,
        lesson_data,
        ink_prediction,
        proper_prediction,
        network,
        prompt,
        shared_reader,
        state,
    )
    scripts = {m.__name__: state.hashfile(m.__file__) for m in modules}
    scripts[__name__] = state.hashfile(__file__)
    return dict(
        revision=base.about["revision"],
        initial=pin,
        settings=asdict(settings),
        collection=source.identity,
        count=len(source),
        steps=len(order),
        order=lesson_data.identifier(order),
        versions=dict(
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            numpy=np.__version__,
            dtype=str(base.net.lm_head.weight.dtype),
            source=scripts,
        ),
        loss=dict(
            agreement=ink_prediction.RHO,
            prefix=list(ink_prediction.LEVELS),
            cap=lesson.MAX_REPLY,
        ),
        optimizer=dict(betas=[0.9, 0.95], decay=0.01, fused=fused, clip=1.0),
    )


def fit(
    base,
    source,
    out,
    *,
    start="original",
    settings=Settings(),
    resume=False,
    every=16,
    pause=None,
    progress=None,
):
    """Accumulate a batch from individual examples. A pause follows a committed step."""
    tic = perf_counter()
    order = settings.plan(len(source))
    if (
        not (integer(every) and every > 0)
        or pause is not None
        and not (integer(pause) and 0 < pause < len(order))
    ):
        raise ValueError(
            "Checkpoint frequency must be positive. Pause before the terminal step."
        )
    if (
        base.about.get("arm", "original") != "original"
        or torch.is_inference_mode_enabled()
        or not torch.is_grad_enabled()
    ):
        raise ValueError("Start with an unmodified backbone and enable gradients")
    if not isinstance(resume, bool):
        raise ValueError("Expected a resume flag")
    with base.lock, state.writing(out, resume=resume) as root:
        delta, pin = initial(base, start, settings.seed)
        delta.requires_grad_(True).train()
        device = base.net.lm_head.weight.device
        cfg = checks(settings, source, base, order, pin, device.type == "cuda")
        hp = cfg["optimizer"]
        op = torch.optim.AdamW(
            delta.parameters(),
            lr=settings.peak,
            betas=tuple(hp["betas"]),
            weight_decay=hp["decay"],
            fused=hp["fused"],
        )
        history, old = state.resume(root, cfg, delta, op) if resume else ([], None)
        previous = len(history)
        if pause is not None and pause <= previous:
            raise ValueError("The pause must follow the restored step")
        pi = ink_prediction.Hierarchy.load(device=device)
        if settings.score == "power":
            pi = proper_prediction.Power(pi)
        begin = perf_counter()
        saved = old
        for j in range(previous + 1, len(order) + 1):
            indices = order[j - 1]
            report = lesson.optimize(
                base.net,
                delta,
                op,
                pi,
                source.examples(base, indices),
                len(indices),
                lesson.rate(j, len(order), settings.peak),
            )
            history.append(dict(step=j, **report))
            checkpoint = j % every == 0 or j in (pause, len(order))
            if checkpoint:
                saved = state.snapshot(root, cfg, delta, op, history)
            if progress:
                progress(
                    dict(
                        step=j,
                        total=len(order),
                        elapsed_s=perf_counter() - begin,
                        checkpoint=saved if checkpoint else None,
                        **report,
                    )
                )
            if j == pause:
                break
        if len(history) == len(order):
            status = "complete"
            weight = state.finish(root, cfg, delta, history)["weights"]
        else:
            status = "paused"
            weight = None
        recent = history[previous:]
        return dict(
            status=status,
            collection=source.identity,
            examples=len(source),
            processed=sum(x["answers"] for x in recent),
            actions=sum(x["actions"] for x in recent),
            completed=len(history),
            steps=len(order),
            first=previous + 1,
            checkpoint=saved,
            restored=old,
            initial=pin,
            weights=weight,
            parameters=sum(x.numel() for x in delta.parameters()),
            setup_s=begin - tic,
            train_and_save_s=perf_counter() - begin,
        )


@contextmanager
def personalized(base, folder):
    """Mount one finished local update. A failed or partial run cannot be served."""
    if base.about.get("arm", "original") != "original":
        raise ValueError("Cannot stack two visual updates on the same reader")
    with base.lock:
        delta, pin = initial(base, Path(folder), lesson.SEED)
        delta.requires_grad_(False).eval()
        components = dict(
            base.about["components"],
            location=0,
            adaptation=sum(p.numel() for p in delta.parameters()),
        )
        about = dict(
            base.about,
            model="sightline",
            arm="personal",
            adapter_sha256=pin,
            spatial=None,
            components=components,
            parameters=sum(components.values()),
            backbone=base.about["source"],
            source=base.about["source"] + " + local lessons",
        )
        with delta.apply_to(base.net.model):
            local = shared_reader.Reader(
                base.net, base.proc, about, eye=base.camera.eye, field=None, approved=()
            )
            yield local
