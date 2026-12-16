"""Repeat the registered glyph-law panels for compatible visual writer continuations.

A study supplies its own path- and SHA-checked release resolver. It never
receives a target. New names must be distinct across studies since original
private ledgers are indexed by arm. Old observations are read-only.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable

import torch

from radial.ilm.checkpoint import CheckpointPen
from research.glyph_law import inputs as src, emit as parent, fit as base
from research.glyph_law.emit import raw, suites, old, external, limits, roster
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write


def writer(file, pin, device):
    model = CheckpointPen(file, pin, device=device)
    if model.mode != "shared":
        raise ValueError("Expected the ordinary hierarchical drawing head")
    model.writer.spec = dict(replay=read(src.PUBLIC.parent / "fit.json")["replay"])
    sizes = dict(
        writer=model.parameters,
        camera=sum(p.numel() for p in model.writer.camera.parameters()),
        in_loop_projection=0,
        surfaces=model.writer.model.paint.total,
    )
    if {"readout", "exact"} & set(vars(model)) or model.reader is not None:
        raise ValueError("No spelling map at emission time")
    return model, sizes


def precision():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def cache_for(model):
    return old.CameraCache(
        model.writer.camera, capacity=old.OPTIONS["cache_bytes"], maximum=old.OPTIONS["max_items"]
    )


@dataclass(frozen=True)
class Panel:
    root: Path
    arms: tuple[str, ...]
    protocol: str
    code: tuple[str, ...]
    resolve: Callable[[str, str], tuple[Path, str]]

    def __post_init__(self):
        if (
            not self.arms
            or len(set(self.arms)) != len(self.arms)
            or set(self.arms) & set(parent.COHORTS["translations"])
            or any(not a.isidentifier() or a in {"result", "freeze"} for a in self.arms)
        ):
            raise ValueError("Use distinct study labels")

    def declarative(self, task):
        if task not in parent.COHORTS:
            raise ValueError("Unavailable benchmark")
        code = ("radial/ilm/checkpoint.py", "research/glyph_law/continuations.py", *self.code)
        return dict(
            base=parent.declarative(task), protocol=self.protocol, extras={k: sha(k) for k in code}
        )

    def public(self, task, arm):
        return self.root / task / (arm + ".json")

    def sealed(self, task):
        return self.public(task, "freeze")

    def verify(self, task, arm, signal, registry, binding):
        document = self.public(task, arm)
        if arm not in self.arms or not signal or sha(document) != signal:
            raise ValueError("Missing external arm signature")
        report = read(document)
        assert report["binding"] == binding and report["arm"] == arm
        assert report["model"] == self.resolve(arm, report["release"])[1]
        assert set(report["outputs"]) == set(suites(task)) == set(registry)
        for suite, r in report["outputs"].items():
            field = "id" if task == "translations" else "uid"
            count = 0
            for result, case in zip(
                load_rows(raw(task, arm, suite), r["file"]), registry[suite], strict=True
            ):
                if result[field] != case[field]:
                    raise ValueError("Mismatched request address")
                count += 1
            assert count == r["n"]
        limits(report["cost"])
        return report

    def combined(self, task, prior, signals):
        if tuple(signals) != self.arms:
            raise ValueError("Require all declared continuations")
        registry, reports = parent.check(task, prior)
        binding = self.declarative(task)
        assert binding["base"] == read(parent.sealed(task))["binding"]
        additions = {k: self.verify(task, k, pin, registry, binding) for k, pin in signals.items()}
        assert all(a["parameters"] == reports["shared"]["parameters"] for a in additions.values())
        return registry, reports | additions

    def check(self, task, freeze):
        if not freeze or not __debug__ or sha(self.sealed(task)) != freeze:
            raise ValueError("Supply an authenticated joint release")
        r = read(self.sealed(task))
        assert r["binding"] == self.declarative(task)
        return self.combined(task, r["prior"], r["arms"])

    def join(self, task, prior, *signals):
        src.bounds(8, False)
        if self.sealed(task).exists():
            raise FileExistsError("Already closed")
        pins = dict(zip(self.arms, signals, strict=True))
        self.combined(task, prior, pins)
        write(self.sealed(task), dict(prior=prior, binding=self.declarative(task), arms=pins))
        print("terminal", sha(self.sealed(task)), task, flush=True)

    def generation(self, task, arm, pin):
        started = perf_counter()
        src.bounds(16, True)
        if self.sealed(task).exists() or arm not in self.arms or self.public(task, arm).exists():
            raise ValueError("Require a fresh release name")
        for name in suites(task):
            if raw(task, arm, name).exists():
                raise FileExistsError(name)
        binding = self.declarative(task)
        file, weights = self.resolve(arm, pin)
        reg = roster(task)
        precision()
        with old.job(0.78) as owner, torch.inference_mode():
            assert owner.world == 1
            first = old.energy(owner.gpus)
            model, params = writer(file, weights, owner.device)
            if task == "retention":
                source = old.plan.Sources()
                cache = cache_for(model)
            torch.cuda.synchronize()
            init = perf_counter() - started
            print("restored", task, arm, round(init, 3), flush=True)
            outputs = {}
            for name in suites(task):
                note = {k: Counter() for k in ("initial", "visits", "follow")}
                if task == "translations":
                    rows = external.pictures(reg[task], model)
                else:
                    cache.clear()
                    rows = old.calls(name, model.writer, source, cache, reg, note)
                start = perf_counter()
                digest = save_rows(raw(task, arm, name), rows)
                torch.cuda.synchronize()
                elapsed = perf_counter() - start
                outputs[name] = dict(
                    file=digest,
                    seconds=elapsed,
                    n=len(reg[name]),
                    events={k: dict(v) for k, v in note.items()},
                )
                print("closed", name, len(reg[name]), round(elapsed, 3), digest, flush=True)
            last = old.energy(owner.gpus)
            usage = old.resources(started)
            limits(usage)
            assert binding == self.declarative(task) and (file, weights) == self.resolve(arm, pin)
            dest = self.public(task, arm)
            write(
                dest,
                dict(
                    arm=arm,
                    release=pin,
                    model=weights,
                    binding=binding,
                    init=init,
                    outputs=outputs,
                    parameters=params,
                    cost=usage,
                    start=first,
                    end=last,
                    board_joules=base.joules(first, last),
                ),
            )
            signal = sha(dest)
            self.verify(task, arm, signal, reg, binding)
            print("terminal", signal, task, arm, flush=True)
