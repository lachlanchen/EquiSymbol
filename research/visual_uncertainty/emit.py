"""Run three frozen readers without any page transcription or outcome in their inputs."""

from __future__ import annotations

from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch

from equisymbol.uncertain_page import Reader
from equisymbol.visual_runs import expected
from equisymbol.visual_moments import MODES, logits
from radial.ilm.paper import BookInput
from radial.stream_visual_quotation import blank_question
from research.pooled_reader import index
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows
from research.visual_language import measure
from research.visual_reading import emit as original

PUBLIC = Path("evidence/stream-v1/visual-uncertainty")
PRIVATE = Path(".local/stream-v1/visual-uncertainty")
STUDY = original.Study("new", PUBLIC, PRIVATE, MODES, measure.ORIGINAL.views)
PROTOCOL = "c8bb1d925c242cda7c0d76d9b6cfb907eb7ead66780df78fcc8cf497cbedbab6"
CODE = (
    "research/visual_uncertainty/emit.py",
    "equisymbol/visual_runs.cpp",
    "equisymbol/visual_runs.py",
    "equisymbol/visual_moments.py",
    "equisymbol/uncertain_page.py",
    "radial/ilm/line_geometry.py",
    "radial/stream_attention_transfer.py",
    "radial/stream_pointer_vision.py",
    "radial/stream_visual_quotation.py",
    "radial/stream_visual_encoder.py",
    "radial/stream_image_pointer.py",
)


def signatures(predecessor):
    if not __debug__ or sha(PUBLIC / "protocol.md") != PROTOCOL:
        raise ValueError("Require the full field protocol")
    doc = measure.frozen(predecessor)
    return dict(
        protocol=PROTOCOL,
        predecessor=predecessor,
        assembly=doc["bindings"],
        code={k: sha(k) for k in CODE},
        practice=index.bindings(),
    )


def closed(pin):
    if not __debug__ or sha(STUDY.freeze) != pin:
        raise ValueError("Bind the original output freeze from an independent address")
    card = read(STUDY.freeze)
    assert card["bindings"] == signatures(card["bindings"]["predecessor"])
    assert card["files"] == {k: sha(STUDY.archive / k) for k in original.FILES}
    assert card["calls"] == 12288 and card["timed"] == 2304
    assert set(card["models"]) == set(MODES)
    return card


@torch.inference_mode()
def practice(model):
    """For point masses compare the complete reader on real training pictures."""
    face = BookInput("trained")
    tested = []
    net = model.context.layer
    for group, idx, q, text in islice(index.original(), 16):
        a, b = [face.stream(z).blind().visual for z in (q, text)]
        sample = model.context.observe([(a, b)])
        page, bank = sample.page, sample.bank
        ids = page.source[0].cpu().numpy()
        assert len(ids) == len(a) + len(b)
        question = ids[: len(a)]
        field = expected(question, question[:, None] == ids[len(a) :][None, :])
        assert np.array_equal(np.rint(255 * field).astype("u1"), page.layout[0].cpu().numpy())
        for erase in (False, True):
            obs = blank_question(page) if erase else page
            z = field.copy()
            if erase:
                z[:, 8:] = 0
            marks = torch.from_numpy(z[None]).to(bank.device)
            rows = net.encoder.optical(bank.float())[obs.source.long()]
            fast = logits(net, rows, marks, obs.sizes)
            slow = net(obs, bank)
            assert torch.equal(fast.isfinite(), slow.isfinite())
            diff = float((fast - slow).nan_to_num().abs().max().item())
            i, j = (int(x.argmax().item()) for x in (fast, slow))
            tested.append(
                dict(
                    group=int(group),
                    index=int(idx),
                    positions=len(ids),
                    equal=i == j,
                    erased=erase,
                    max_drift=diff,
                )
            )
    assert len(tested) == 32
    return dict(
        tested=32,
        sources=16,
        cells=sum(x["positions"] for x in tested[::2]),
        equal=sum(x["equal"] for x in tested),
        max_drift=max(x["max_drift"] for x in tested),
        rows=sha256(json.dumps(tested, sort_keys=True).encode()).hexdigest(),
    )


def scan(f):
    return dict(
        n=len(f),
        size=list(f.original.size),
        boxes=f.boxes.tolist(),
        original=original.hash_cells(f.stream().cells),
        anonymized=original.hash_cells(f.stream(proposed=True).cells),
        choices=[int(x) if x >= 0 else None for x in f.choices],
        confidence=[float(p) for p in f.confidence],
    )


def query(system, question, raw, which, erased, device):
    """One call. No observation or cut is shared with another question."""
    original.large.time.sync(device)
    start = perf_counter_ns()
    answer = observation = None
    error = reason = None
    q = system.model.prepare(question)
    try:
        observation = system.observe(q, raw, controls=which != "runs")
    except ValueError as exc:
        if str(exc) not in (
            "No detected centers",
            "Excessive crop count or area",
            "No valid sequence of lines",
            "Invalid or excessive line detections",
            "No visible line",
            "Image band exceeds limit",
            "Page too wide",
        ):
            raise
        error, reason = "camera", str(exc)
    if observation is not None:
        if observation.head is None:
            error, reason = "width", "recovered length exceeds the registered window"
        else:
            answer = observation.answer(system.attention, which, erase=erased)
    original.large.time.sync(device)
    middle = perf_counter_ns()
    if answer is not None:
        reading = answer.spelling()
        text = reading.text
        holes = list(reading.holes)
    original.large.time.sync(device)
    stop = perf_counter_ns()
    record = dict(error=error, reason=reason, question=q.working.fingerprint, length=len(q))
    if answer is not None:
        record.update(
            left=answer.left,
            right=answer.right,
            score=answer.probability,
            visible=answer.visual.fingerprint,
            observed=answer.evidence.fingerprint,
            spelling=text,
            holes=holes,
        )
    timing = dict(physical=middle - start, ns=stop - start)
    return None if observation is None else observation.field, answer, record, timing


def one(system, meta, docs, archives, scans, device):
    pages, crops, answers, seen, marks = archives
    q = docs[meta["ordinal"]]["questions"][meta["slot"]]
    assert sha256(q.encode()).hexdigest() == meta["question"]
    photo = meta["raster"]
    raw = pages.read(photo)
    field, answer, rec, timing = query(
        system, q, raw, meta["camera"], meta["condition"] == "erased", device
    )
    if answer is not None:
        for name in ("visual", "evidence"):
            rec[name] = original.large.put(answers, marks, original.serialize(getattr(answer, name)))
    stamp = None
    if field is not None:
        # This table is used only to authenticate byte agreement after timing.
        # It holds digests, never pixels, boxes, question features or answers.
        check = sha256(
            field.boxes.tobytes() + field.choices.tobytes() + field.confidence.tobytes()
        ).digest()
        if photo not in scans:
            record = json.dumps(
                scan(field), sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
            key = original.large.put(crops, seen, record)
            stamp = (check, key)
        else:
            prior, key = scans[photo]
            assert check == prior
            stamp = (check, key)
        rec["scan"] = key
    assert stamp == scans.setdefault(photo, stamp)
    return dict(**meta, reply=rec, **timing)


def sweep(system, arm, docs, photos, archives, checks, log, start, device):
    cases = list(original.work(STUDY, docs, photos, arm))
    rows = []
    for i, meta in enumerate(cases, 1):
        rows.append(one(system, meta, docs, archives, checks, device))
        if i % 512 == 0:
            print("complete", arm, i, round(perf_counter() - start, 1), flush=True)
            original.train.guard(start)
    for j, i in original.q.sweeps(rows):
        r = one(system, cases[i], docs, archives, checks, device)
        same = r["reply"] == rows[i]["reply"]
        log.append(
            dict(
                sweep=j,
                camera=arm,
                index=i,
                verified=same,
                ns=r["ns"],
                physical=r["physical"],
                difference=None if same else r["reply"],
            )
        )
    return rows


@torch.inference_mode()
def main(pin):
    started = perf_counter()
    original.train.bounds(20, True)
    original.numerical()
    if STUDY.archive.exists() or STUDY.freeze.exists():
        raise FileExistsError("Retain the first measurement")
    meta = signatures(pin)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with original.train.job(0.68) as owner, TemporaryDirectory(dir=PRIVATE) as tmp:
        assert owner.world == 1
        device = owner.device
        folder = Path(tmp)
        (folder / "pages.zip").hardlink_to(measure.STUDY.archive / "pages.zip")
        _, docs, photos = original.enrollment(STUDY)
        before = original.train.energy(owner.gpus)
        torch.cuda.reset_peak_memory_stats(device)
        t = perf_counter()
        model, inventory = measure.reload(meta["assembly"], "joint", device)
        assert inventory["total"] == 21_156_826
        system = Reader(model, capture=True)
        torch.cuda.synchronize(device)
        ready = perf_counter() - t
        trained = practice(model)
        print("training references only", trained, flush=True)
        register = original.hash_cells(system.register)
        assert register == read(measure.STUDY.freeze)["register"]
        records = []
        timing = []
        modes = {}
        checks = {}
        with ZipFile(folder / "pages.zip") as images, ZipFile(
            folder / "crops.zip", "x", compression=ZIP_DEFLATED
        ) as crops, ZipFile(folder / "answers.zip", "x", compression=ZIP_DEFLATED) as outputs:
            archives = (images, crops, outputs, set(), set())
            for arm in MODES:
                a = original.train.energy(owner.gpus)
                rows = sweep(system, arm, docs, photos, archives, checks, timing, started, device)
                b = original.train.energy(owner.gpus)
                cost = original.train.guard(started)
                modes[arm] = dict(
                    inventory=inventory,
                    calls=len(rows),
                    energy=[a, b],
                    peak=cost["allocated"],
                    reserved=cost["reserved"],
                    load=ready,
                )
                records.extend(rows)
        assert len(checks) == 1024 and len(records) == 12288 and len(timing) == 2304
        save_rows(folder / "calls.gz", records)
        save_rows(folder / "clock.gz", timing)
        assert signatures(pin) == meta
        cost = original.train.guard(started)
        assert cost["wall_seconds"] < 5400
        manifest = dict(
            bindings=meta,
            before=before,
            models=modes,
            practice=trained,
            calls=len(records),
            timed=len(timing),
            register=register,
            kernel=system.kernels,
            derived_bytes=system.aux_bytes,
            shared_load_seconds=ready,
            files={f: sha(folder / f) for f in original.FILES},
            cost=cost,
        )
        folder.rename(STUDY.archive)
        write(STUDY.freeze, manifest)
        print("measured", sha(STUDY.freeze), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
