"""Freeze every timed and untimed call before the comparison to the source regions."""

from __future__ import annotations

from itertools import islice
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from equisymbol.alphabet_attention import AlphabetReader
from equisymbol.alphabet_lines import measure
from equisymbol.alphabet_tiles import scratch
from equisymbol.uncertain_page import Reader, image, prepare
from equisymbol.visual_features import pack
from equisymbol.visual_runs import expected

from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.reading_transfer import emit as transfer
from research.visual_uncertainty import emit as uncertainty
from research.visual_reading import emit as base, reserve
from research.pooled_reader import index

PUBLIC = Path("evidence/stream-v1/alphabet-attention")
PRIVATE = Path(".local/stream-v1/alphabet-attention")
NAMES = ("dense", "streamed")
STUDY = base.Study("new", PUBLIC, PRIVATE, NAMES, reserve.VIEWS)
PROTOCOL = "8dc35e088e7f75da112935fa0894bb9eb537dbe1596f9d6de24f2f2bc14909ec"
CODE = tuple(
    sorted(
        set(
            (
                *transfer.CODE,
                *uncertainty.CODE,
                "equisymbol/alphabet_lines.cpp",
                "equisymbol/alphabet_lines.py",
                "equisymbol/alphabet_attention.py",
                "equisymbol/alphabet_tiles.py",
                "research/alphabet_attention/emit.py",
            )
        )
    )
)


def bindings(interaction, runs):
    if not __debug__ or sha(PUBLIC / "protocol.md") != PROTOCOL:
        raise ValueError("Specify the sealed method")
    a = transfer.closed(interaction)
    b = uncertainty.closed(runs)
    x = a["bindings"]
    assert x["inputs"][5] == b["bindings"]["predecessor"]
    assert a["pages"] == b["files"]["pages.zip"] == sha(transfer.PRIOR.archive / "pages.zip")
    return dict(
        inputs=[interaction, runs],
        protocol=PROTOCOL,
        assembly=x,
        pages=a["pages"],
        code={p: sha(p) for p in CODE},
    )


def closed(pin):
    if not __debug__ or sha(STUDY.freeze) != pin:
        raise ValueError("An independent receipt is required")
    release = read(STUDY.freeze)
    assert release["bindings"] == bindings(*release["bindings"]["inputs"])
    assert release["files"] == {f: sha(STUDY.archive / f) for f in base.FILES}
    assert release["files"]["pages.zip"] == release["bindings"]["pages"]
    assert release["calls"] == 8192 and release["timed"] == 1536
    assert set(release["models"]) == set(NAMES)
    return release


def verify_blocks(first, second, states, gap, question):
    labels, q, keep, head = first._question(question)
    assert head.shape[0] == len(question)
    g = torch.as_tensor(gap, device=states.device)
    a, w, x = first._moments(states, g, q, keep, True)
    b, j, y = second._moments(states, g, q, keep, True)
    # The class maximum is computed independently of the running denominator.
    # fp16 products can vary with the dot schedule, especially on nearly tied sites.
    assert np.array_equal(a[0], w.cpu().numpy()) and np.array_equal(b[0], j.cpu().numpy())
    assert a.shape == b.shape == (3 + len(question), len(states))
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert ((0 <= b[2:]) & (b[2:] <= 1)).all()
    good = a[0] == b[0]
    errors = np.abs(a[2:] - b[2:])
    winners = (labels[:, None] == b[0][None, :]) & (labels[:, None] >= 0)
    if not np.array_equal(b[3:][winners], np.broadcast_to(b[2], winners.shape)[winners]):
        raise ArithmeticError("Query disagrees with the probability used to select the class")
    support = min(64, len(states))
    keys = second.eye.key(states[:support]).to(second.keys.dtype)
    # A complete dense reference for normalization at the first centers,
    # including the probability for all omitted visual identities.
    z = (keys @ second.keys.T).float() * second.scale
    probability = z.double().softmax(-1)
    probability[g[:support]] = 0
    probability[g[:support], 0] = 1
    repeated = []
    # Probe the *actual* candidate query lookup for every possible class.
    # This exhaustive comparison is confined to training, outside timing.
    for first_id in range(0, len(second.keys), 960):
        ids = torch.arange(first_id, min(first_id + 960, len(second.keys)), device=states.device)
        field, _, _ = second.contraction(
            keys,
            second.keys,
            second.values,
            second.scale,
            second.space.slots,
            g[:support],
            ids,
            torch.ones_like(ids, dtype=torch.bool),
            0.5,
        )
        repeated.append(field[3:].T)
    full = torch.cat(repeated, 1).double()
    normalization = (full.sum(-1) - 1).abs().max().item()
    distribution = (probability - full).abs().max().item()
    assert normalization < 2e-5 and distribution < 0.02
    assert torch.equal(full.argmax(-1), j[:support])
    error = (x - y).abs()
    qerror = expected(labels, a[3:]) - expected(labels, b[3:])
    return dict(
        positions=len(states),
        winners=int(good.sum()),
        proposed=int((a[1] == b[1]).sum()),
        dense_check=support,
        normalization=normalization,
        distribution=distribution,
        mode_mass=float(errors[0].max()),
        agreements=float(errors[1:].max()),
        embedding=error.max().item(),
        rmse=error.square().mean().sqrt().item(),
        layout=float(np.abs(qerror).max()),
    )


def trial(dense, streamed):
    """Training material only. No selected answers or answer labels enter this check."""
    faces = {k: reserve.Print(k) for k in reserve.FONTS}
    checkpoints = []
    for group, j, q, body in islice(index.original(), 32):
        question = dense.model.prepare(q).working.visual
        fast = streamed.model.prepare(q).working.visual
        assert fast.fingerprint == question.fingerprint
        picture = faces["en" if not group else "zh"].print(body)[0]
        for view in reserve.VIEWS:
            im = image(reserve.encode(picture, view))
            field = measure(im)
            ink, lines = prepare(im)
            assert np.array_equal(field.ink, ink)
            assert field.boxes.tolist() == [
                [*b.box, round(b.scale * (b.box[2] - b.box[0])), b.picture.width] for b in lines
            ]
            for (i, x), (k, y) in zip(pack(lines), field.batches(), strict=True):
                assert i == k and np.array_equal(x, y)
            box, gap, s = dense._centers(im)
            box2, gap2, t = streamed._centers(im)
            assert np.array_equal(box, box2) and np.array_equal(gap, gap2) and torch.equal(s, t)
            # Always exercise the optical kernel. For an overlong grid only
            # the numerical probe is shortened. The actual call must refuse it.
            limit = 960 - len(question)
            item = verify_blocks(dense, streamed, s[:limit], gap[:limit], question)
            checkpoints.append(dict(**item, view=view, full=len(s), oversize=len(s) > limit))

    def maximum(k):
        return max(x[k] for x in checkpoints)

    def total(k):
        return sum(x[k] for x in checkpoints)

    table = dict(
        pages=len(checkpoints),
        requests=32,
        total_centers=total("full"),
        oversize=total("oversize"),
        classes=len(streamed.keys),
        checks={k: total(k) for k in ("positions", "winners", "proposed", "dense_check")},
        max_error={
            k: maximum(k)
            for k in (
                "normalization",
                "distribution",
                "mode_mass",
                "agreements",
                "embedding",
                "rmse",
                "layout",
            )
        },
        scratch_960=scratch(960, len(streamed.keys)),
        single_dense_f32_plane_960=960 * len(streamed.keys) * 4,
    )
    print("check", table, flush=True)
    assert table["pages"] == 64 and total("positions") > 0
    # Bounds cover the reduction order of half-precision matrix products.
    assert maximum("agreements") < 0.02 and maximum("mode_mass") < 0.02
    assert maximum("rmse") < 0.005 and total("winners") >= 0.999 * total("positions")
    return table


@torch.inference_mode()
def main(*pins):
    start = perf_counter()
    base.train.bounds(20, True)
    base.numerical()
    if STUDY.archive.exists() or STUDY.freeze.exists():
        raise FileExistsError("Retain all original answers")
    b = bindings(*pins)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with base.train.job(0.68) as owner, TemporaryDirectory(dir=PRIVATE) as tmp:
        assert owner.world == 1
        device = owner.device
        folder = Path(tmp)
        (folder / "pages.zip").hardlink_to(transfer.PRIOR.archive / "pages.zip")
        _, docs, photos = base.enrollment(STUDY)
        before = base.train.energy(owner.gpus)
        torch.cuda.reset_peak_memory_stats(device)
        t = perf_counter()
        model, inventory = transfer.load(b["assembly"], "interaction", device)
        torch.cuda.synchronize(device)
        load = perf_counter() - t
        assert inventory["total"] == 21156826
        systems = {}
        startup = {}
        for arm, cls in zip(NAMES, (Reader, AlphabetReader), strict=True):
            t = perf_counter()
            system = cls(model, capture=True)
            torch.cuda.synchronize(device)
            startup[arm] = perf_counter() - t
            systems[arm] = system
        register = base.hash_cells(system.register)
        assert register == read(uncertainty.STUDY.freeze)["register"]
        trained = trial(*systems.values())
        observed = base.train.guard(start)
        calls = []
        timing = []
        models = {}
        with (
            ZipFile(folder / "pages.zip") as pages,
            ZipFile(folder / "crops.zip", "x", compression=ZIP_DEFLATED) as crops,
            ZipFile(folder / "answers.zip", "x", compression=ZIP_DEFLATED) as outputs,
        ):
            archives = pages, crops, outputs, set(), set()
            for arm, system in systems.items():
                checks = {}
                times = []
                # Both systems implement exactly the same Runs input law.
                # Keep distinct raw records under their own execution names.
                a = base.train.energy(owner.gpus)
                torch.cuda.reset_peak_memory_stats(device)
                resident = torch.cuda.memory_allocated(device)
                data = uncertainty.sweep(
                    system, "runs", docs, photos, archives, checks, times, start, device
                )
                end = base.train.energy(owner.gpus)
                assert len(data) == 4096 and len(times) == 768 and len(checks) == 1024
                for row in (*data, *times):
                    assert row["camera"] == "runs"
                    row["camera"] = arm
                cost = base.train.guard(start)
                models[arm] = dict(
                    inventory=inventory,
                    calls=len(data),
                    energy=[a, end],
                    resident=resident,
                    peak=cost["allocated"],
                    reserved=cost["reserved"],
                    load=load + startup[arm],
                    derived_bytes=system.aux_bytes,
                )
                calls.extend(data)
                timing.extend(times)
        for name, values in (("calls.gz", calls), ("clock.gz", timing)):
            h = save_rows(folder / name, values)
            assert list(load_rows(folder / name, h)) == values
        assert b == bindings(*pins)
        cost = base.train.guard(start)
        assert cost["wall_seconds"] < 3600
        proof = dict(
            bindings=b,
            before=before,
            models=models,
            register=register,
            startup=startup,
            practice=trained,
            practice_cost=observed,
            kernel=system.kernels,
            geometry=system.geometry,
            shared_load_seconds=load,
            calls=len(calls),
            timed=len(timing),
            files={k: sha(folder / k) for k in base.FILES},
            cost=cost,
        )
        folder.rename(STUDY.archive)
        write(STUDY.freeze, proof)
        print("measured", sha(STUDY.freeze), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
