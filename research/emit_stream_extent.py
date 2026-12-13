"""Full-page visual predictions on every reserved fold. No answer keys."""

from __future__ import annotations
from contextlib import ExitStack
from pathlib import Path
import tempfile
import time
import sys
import zipfile

import fitz
import numpy as np
from safetensors.torch import load_file
import torch

from radial.stream_dictionary import Reader, array, winner
from radial.stream_entry_extent import proposals
from radial.stream_entry_pixels import canvas, upright
from radial.stream_sign_readings import native
from research.stream_legend import read, write, sha
from research.stream_runtime import job
from research import train_stream_extent as fit
from research.emit_stream_entries import row_picture
from research.stream_entry_inventory import PUBLIC, BOOKS, original, source, fingerprint
from research.reserve_stream_entries import RESERVE

NAMES = ("locator", "conditional", "locator-low", "conditional-low")
KEYS = NAMES + tuple(n + "/pixels" for n in NAMES)
CAL = fit.OUT / "cutoffs.json"
SOURCES = (
    "research/emit_stream_extent.py",
    "research/grade_stream_extent.py",
    "research/grade_stream_entries.py",
    "research/emit_stream_entries.py",
    "research/stream_legend.py",
    "radial/stream_dictionary.py",
    "radial/stream_folio.py",
    "radial/stream_exchange.py",
    "radial/stream_sign_readings.py",
)


def frozen(part):
    return fit.OUT / (part + "-freeze.json")


def outputs(part):
    return fit.LOCAL / ("predictions-" + part)


def inputs(part, k, registration):
    folder = fit.path(k) / part
    table = registration["each"][k]["parts"][part]
    for name in ("scans.json", "requests.npy"):
        assert sha(folder / name) == table["files"][name]
    pages = read(folder / "scans.json")
    fields = np.load(folder / "requests.npy", allow_pickle=False)
    assert len(pages) == table["pages"] and len(fields) == table["requests"]
    return pages, fields


def verify_fit(schedule, k, pin):
    path = fit.terminal(k)
    if sha(path) != pin:
        raise ValueError(f"Unrecognized model in {k}")
    trained = read(path)
    assert trained["schedule"] == schedule and trained["fold"] == k
    assert trained["subset"] == read(fit.REG)["each"][k]["parts"]["fit"]
    specs = read(fit.SCHEDULE)["models"]
    assert set(trained["models"]) == set(fit.ARMS)
    for a in fit.ARMS:
        row = trained["models"][a]
        assert row["weights"] == sha(fit.weights(k, a)) and row["updates"] == specs[a]["steps"]
    return trained


def verified(schedule, fits):
    record, reg, _, _ = fit.plan(schedule)
    assert len(fits) == len(fit.SPLITS)
    for k in fit.SPLITS:
        verify_fit(schedule, k, fits[k])
    inventory = PUBLIC / "inventory.json"
    assert sha(inventory) == read(RESERVE)["inventory"]
    declared = read(inventory)["inputs"]
    assert all(sha(source(b)) == declared[b] for b in BOOKS)
    return reg


def restore(schedule, k, pin, device):
    verify_fit(schedule, k, pin)
    out = {}
    for a in fit.ARMS:
        module = fit.network(a)
        module.load_state_dict(load_file(str(fit.weights(k, a))))
        out[a] = module.eval().requires_grad_(False).to(device)
    return out


@torch.inference_mode()
def predict(models, device, image, query):
    # The two proposals for a given locator use the same full-page forward pass.
    # Each candidate pool has its own word batch at its actual inference size.
    page = upright(image)
    x = array([255 - canvas(page)], device)
    unique = {}
    cases = {}
    elapsed = {}
    for net in ("locator", "conditional"):
        reader = Reader(models[net], models["balanced"], 0, device)
        t0 = time.perf_counter()
        z, edges = reader.locator(x)
        z, edges = z[0].cpu(), edges[0].cpu()
        elapsed[net + "/locate"] = time.perf_counter() - t0
        for suffix, cut in (("", 0.03), ("-low", 0.001)):
            t0 = time.perf_counter()
            name = net + suffix
            options = proposals(z, edges, threshold=cut)
            index = reader.use(page, options)
            matrix = reader.scores(index, query)
            chosen = [unique.setdefault(p, len(unique)) for p in options]
            for key, method in [(name, "balanced/both"), (name + "/pixels", "pixels")]:
                mat = matrix[method]
                best = [winner(scores, options) for scores in mat]
                cases[key] = dict(options=chosen, scores=mat, best=best)
            elapsed[name + "/match"] = time.perf_counter() - t0
    return list(unique), cases, elapsed


def apply(arms, cutoffs):
    for name, v in arms.items():
        v["choices"] = [
            j if j is not None and scores[j] >= cutoffs[name] else None
            for j, scores in zip(v["best"], v["scores"], strict=True)
        ]


def code():
    return {p: sha(p) for p in SOURCES}


def load_calibration(pin):
    if sha(CAL) != pin:
        raise ValueError("Expected the five calibrated thresholds per setting")
    decision = read(CAL)
    assert decision["dev"] == sha(frozen("dev"))
    first = read(frozen("dev"))
    assert first["code"] == code() and decision["code"] == first["code"]
    return first["schedule"], first["fits"], decision["cutoffs"]


def run(part, pin, *fit_seals):
    start = time.perf_counter()
    cg = fit.base.check_host()
    if not __debug__ or part not in ("dev", "test") or frozen(part).exists() or outputs(part).exists():
        raise ValueError("Refusing invalid part")
    stamp = code()
    if part == "test":
        assert not fit_seals
        schedule, fits, cutoffs = load_calibration(pin)
    else:
        schedule, fits, cutoffs = pin, list(fit_seals), None
    reg = verified(schedule, fits)
    joint = native()
    assert reg["alphabet"] == joint.vocab
    with job(0.56) as run, tempfile.TemporaryDirectory(dir=fit.LOCAL) as tmp:
        temp = Path(tmp)
        folds = []
        with ExitStack() as stack:
            books = {b: stack.enter_context(fitz.open(source(b))) for b in BOOKS}
            archive = stack.enter_context(
                zipfile.ZipFile(temp / "pages.zip", "x", compression=zipfile.ZIP_STORED)
            )
            for k in fit.SPLITS:
                pages, fields = inputs(part, k, reg)
                t0 = time.perf_counter()
                models = restore(schedule, k, fits[k], run.device)
                cost = {
                    "restore": time.perf_counter() - t0,
                    "pdf": 0.0,
                    "prediction": 0.0,
                    "export": 0.0,
                }
                pointer = 0
                count = 0
                rows = []
                per_arm = {}
                for ix, page in enumerate(pages):
                    t0 = time.perf_counter()
                    image = original(books[page["book"]][page["page"] - 1])
                    assert fingerprint(image) == page["pixels"]
                    extent = len(page["ids"])
                    query = fields[pointer : pointer + extent]
                    pointer += extent
                    cost["pdf"] += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    regions, arms, elapsed = predict(models, run.device, image, query)
                    if cutoffs is not None:
                        apply(arms, cutoffs[k])
                    for key, value in elapsed.items():
                        per_arm[key] = per_arm.get(key, 0.0) + value
                    cost["prediction"] += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    pieces = row_picture(archive, joint, upright(image), regions, f"{k}-{ix}")
                    count += len(pieces)
                    rows.append(
                        dict(
                            ids=page["ids"],
                            pixels=page["pixels"],
                            size=image.size,
                            regions=pieces,
                            arms=arms,
                        )
                    )
                    cost["export"] += time.perf_counter() - t0
                assert pointer == len(fields)
                write(temp / f"{k}.json", rows)
                info = dict(
                    fold=k,
                    pages=len(rows),
                    requests=pointer,
                    regions=count,
                    cost=cost,
                    arm_seconds=per_arm,
                )
                folds.append(info)
                print(part, k, pointer, count, cost, flush=True)
        files = {p.name: sha(p) for p in sorted(temp.iterdir())}
        assert code() == stamp and sha(fit.SCHEDULE) == schedule
        temp.rename(outputs(part))
        budget = fit.base.costs(start, cg)
    rec = dict(
        part=part,
        registration=sha(fit.REG),
        schedule=schedule,
        fits=fits,
        code=stamp,
        calibration=pin if part == "test" else None,
        folds=folds,
        files=files,
        cost=budget,
    )
    write(frozen(part), rec)
    print("sealed", part, sha(frozen(part)), budget)


if __name__ == "__main__":
    run(*sys.argv[1:])
