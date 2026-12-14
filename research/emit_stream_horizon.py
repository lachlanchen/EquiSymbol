"""Matched full-picture comparison. Freeze input features and canonical outputs before joining references."""

from __future__ import annotations

from base64 import b64encode
from dataclasses import asdict
from hashlib import sha256
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np
import torch

from radial import stream_parallel_reader as control
from radial.stream_horizon_reader import Horizon, draw
from radial.stream_horizon import solve, Span
from radial.stream_scroll import check, best
from radial.stream_scroll_reader import Scroll
from research import (
    reserve_stream_scroll as pages,
    reserve_stream_glance as mlqa,
    emit_stream_scroll as old,
    train_stream_horizon as train,
)
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write

PUBLIC = train.PUBLIC
HERE = train.PRIVATE
FREEZE = PUBLIC / "freeze.json"
FOLDER = HERE / "replies"
FILES = ("features.bin", "outputs.zip", "answers.gz")
REG = "8688fd036fe6fea943987a1443129e2ae880feaa0a0fe1c47496f8d2f54309e0"
MLQA = "20415eae00fa393e15cd84273440d4eb5ed5669714ea062f226d97cc775516fd"
XQUAD = "54f7ab8cfe38ffbe8fcdeeb3cdecb324c3d3d50f43a938610d6c29aa624076ee"
N = 903 + 1190 * 2
CODE = (
    *old.CODE,
    "research/emit_stream_horizon.py",
    "research/emit_stream_scroll.py",
    "research/reserve_stream_scroll.py",
    "research/reserve_stream_glance.py",
    "radial/stream_horizon_reader.py",
    "radial/stream_parallel_reader.py",
)
KEYS = ("conditional", "greedy", "four", "more")
CONDITIONS = ("intact", "erased")


def sources():
    for row, q, p in mlqa.read_source(MLQA):
        assert row["panel"] == "current"
        yield "mlqa", row["language"], row["index"], q, p
    info = pages.enrolled(XQUAD)
    for lang in pages.LANGS:
        for i, q, p, _ in pages.reopen(pages.PRIVATE / lang, info["sides"][lang]):
            yield "xquad", lang, i, q, p


def requests():
    n = 0
    for collection, lang, idx, q, p in sources():
        assert q == q.strip_labels() and p == p.strip_labels()
        info = dict(
            collection=collection,
            lang=lang,
            index=idx,
            sizes=[len(q), len(p)],
            question=q.fingerprint,
            page=p.fingerprint,
        )
        for condition in CONDITIONS:
            yield dict(info, condition=condition), q, p
            n += 1
    assert n == 2 * N


def authenticate(fit, more):
    if not __debug__ or sha(train.REG) != REG or sha(train.previous.REG) != train.FIXED:
        raise ValueError("Need pinned protocol")
    job = read(train.REG)
    assert job == train.manifest(job["compiled"])
    paths = [train.paths("conditional"), train.previous.paths("more")]
    links = {}
    for arm, pin, reg, (target, path) in zip(
        ("conditional", "more"), (fit, more), (REG, train.FIXED), paths, strict=True
    ):
        assert pin and sha(target) == pin
        item = read(target)
        assert item["arm"] == arm and item["registration"] == reg
        assert item["steps"] == item["total"] == job["total"]["steps"] and item["parameters"] == 381666
        assert item["file"] == str(path / "weights.safetensors") and sha(item["file"]) == item["weights"]
        links[arm] = {k: item[k] for k in ("weights", "final", "initial", "ancestor")}
    assert all(links["conditional"][k] == links["more"][k] for k in ("initial", "ancestor"))
    assert sha(mlqa.REPORT) == MLQA and sha(pages.RESULT) == XQUAD
    return dict(
        pins=[fit, more],
        training=REG,
        controls=links,
        xquad=XQUAD,
        mlqa=MLQA,
        code={k: sha(k) for k in CODE},
    )


def readers(pins, device):
    return Horizon.load(pins[0], device=device), Scroll(control.load("more", pins[1], device=device))


def pixels(page, choice, z, names):
    packet = choice.span.pack()
    span, errors = Span.receive(packet)
    assert not any(errors) and span == choice.span
    output = span.extract(page)
    raw = old.first.serialize(output)
    key = sha256(raw).hexdigest()
    if key not in names:
        names.add(key)
        z.writestr(key, raw)
    return dict(
        left=span.start,
        right=span.stop,
        picture=output.fingerprint,
        packet=b64encode(packet).decode(),
        log_probability=choice.log_probability,
        rgba=key,
        stop="edge",
    )


def put(f, x):
    values = np.asarray(x, dtype="<f4", order="C")
    buf = values.tobytes()
    n = f.write(buf)
    assert n == len(buf)
    return sha256(buf).hexdigest()


@torch.inference_mode()
def emit(folder, nets):
    primary, other = nets
    names = set()
    rows = []
    started = perf_counter()
    with (folder / "features.bin").open("wb") as f, ZipFile(
        folder / "outputs.zip", "x", compression=ZIP_DEFLATED
    ) as z:
        for info, q, page in requests():
            erased = info["condition"] == "erased"
            endpoints = primary.measure(q, page, erased=erased)
            result = solve(endpoints, primary.head)
            active = draw(page, result)
            actions = {
                label: pixels(page, c, z, names)
                for label, c in zip(
                    KEYS[:3], (result.winner, result.greedy, result.first_four), strict=True
                )
            }
            assert active.visual.fingerprint == actions["conditional"]["picture"]
            captured = []
            control_out, _ = other.predict(
                q,
                page,
                ("global",),
                erased=erased,
                record=lambda view, i, x: captured.append((view, i, x)),
            )
            baseline = control_out["global"]
            ((view, i, band),) = captured
            assert i == 0 and view == ("global" if len(q) + len(page) > 960 else "window")
            assert check(band, len(page)).any() and best(band).score == baseline.score
            actions["more"] = old.answer(baseline, page.cells, z, names)
            if len(page) + len(q) <= 960:
                spot = old.old_singleton(other.reader, q, page.cells, erased)
                assert all(spot[k] == actions["more"][k] for k in spot)
            rows.append(
                dict(
                    info,
                    features=put(f, endpoints),
                    control=put(f, band),
                    search=asdict(result),
                    answers=actions,
                )
            )
            if not len(rows) % 400:
                print("requests", len(rows), 2 * N, round(perf_counter() - started, 1), flush=True)
    assert len(rows) == 2 * N
    save_rows(folder / "answers.gz", rows)
    return dict(
        head=primary.head.tolist(),
        requests=len(rows),
        answers=len(rows) * len(KEYS),
        unique=len(names),
        bytes=sum((folder / k).stat().st_size for k in FILES),
        seconds=perf_counter() - started,
        files={k: sha(folder / k) for k in FILES},
    )


def sealed(pin):
    if not __debug__ or not pin or sha(FREEZE) != pin:
        raise ValueError("Need complete output release hash")
    info = read(FREEZE)
    bind = info["bindings"]
    assert bind == authenticate(*bind["pins"])
    assert info["files"] == {k: sha(FOLDER / k) for k in FILES}
    assert info["requests"] == 2 * N and info["answers"] == len(KEYS) * 2 * N
    return info, list(load_rows(FOLDER / "answers.gz", info["files"]["answers.gz"]))


def main(reg, fit, more):
    if reg != REG or FREEZE.exists() or FOLDER.exists():
        raise ValueError("Preserve the original replies")
    start = perf_counter()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    old.first.previous.fit.data.lens.numerical()
    with train.job(0.64) as owner, TemporaryDirectory(dir=HERE) as tmp:
        from pathlib import Path

        assert owner.gpus == (0,) and owner.world == 1
        initial = train.energy(owner.gpus)
        original = authenticate(fit, more)
        nets = readers([fit, more], owner.device)
        folder = Path(tmp)
        report = emit(folder, nets)
        assert authenticate(fit, more) == original
        cost = train.guard(start)
        report.update(bindings=original, energy_mJ=[initial, train.energy(owner.gpus)], cost=cost)
        folder.rename(FOLDER)
        write(FREEZE, report)
        print(sha(FREEZE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
