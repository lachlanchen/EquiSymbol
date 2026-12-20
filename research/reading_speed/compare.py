"""Time the optical layer on the reader device, retaining complete turns."""

from __future__ import annotations

from collections import Counter
from equisymbol.camera_device import DeviceEye
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from equisymbol import reading as api, print_choice
from equisymbol.visual_dialogue import prompt, reading, printed_question
from research.print_transfer import read as transfer
from research.print_reading import frames
from research.reader_access import resolution as sheets
from research.follow_ink.study import start
from research.visual_dialogue import common as c, responses
from research.visual_dialogue.device import tick

BASE = c.BASE / "reading-speed"
WORK = c.HOME / "reading-speed"
RULE = BASE / "protocol.md"
CODE = Path("research/reading_speed")
TRIAL = BASE / "trial.json"
RESULT = BASE / "result.json"
FIRST = "afd4b9e191b411165d3310180262802d87994f54872a4786e0ebde3a91173106"
MODES = ("cpu", "cuda")


def picture_inputs():
    items, album = frames.verified("fit", FIRST)
    with ZipFile(album) as f:
        for g in frames.s.GROUPS:
            subset = [x for x in items if x["group"] == g]
            for r in subset[:2]:
                yield g, r, frames.recover(f, r)[0], None


def scan_inputs(resolution):
    cert = c.read(sheets.E / "resolution.json", resolution)
    c.verify(cert["bindings"])
    assert cert["passed"]
    index = {
        r["i"]: r
        for r in c.consume(sheets.E / "resolution.jsonl.gz", cert["files"])
        if r["role"] == "page" and r["large"]
    }
    assert len(index) == 84
    for i, large, raw, _ in sheets.train_images():
        if large:
            assert c.digest(raw) == index[i]["source"]
            yield "scans", index[i], raw, None


def duration(eye, raw, is_page):
    t = tick()
    item = eye.ingest(raw, page=is_page)
    elapsed = tick() - t
    # The camera is measured once in ingest. Reading its return must not rerun it.
    obs = eye.camera.observe(item)
    if obs.inspection is None:
        raise ValueError("Missing visual observation")
    return item, obs, elapsed


def summarize(item, obs, seconds):
    evidence = obs.inspection.evidence()
    places = tuple((place.box, place.line) for place in item.positions)
    cuts = c.digest(obs.cuts.assets()["glyphs.eqg"]) if obs.cuts else None
    proposal = c.digest(obs.marks.assets()["glyphs.eqg"]) if obs.marks else None
    return dict(
        seconds=seconds,
        n=len(places),
        positions=c.digest(c.orjson.dumps(places)),
        words=item.glyphs.fingerprint,
        crops=cuts,
        proposed=proposal,
        geometry=[evidence["turns"], evidence["deskew"]],
        score=[p.score for p in item.positions],
    )


def view_signature(proc, raw, observed, picker):
    arm = picker.predict(observed.inspection.features)[0]
    request, used, issue = printed_question.present(proc, raw, observed.marks, arm)
    return dict(arm=arm, used=used, issue=issue, prompt=frames.s.prior.info(request))


def observe(readers, case, picker, iteration):
    group, previous, raw, choice = case
    is_page = group == "scans"
    proc = readers["cpu"].model.proc
    queries = {}
    versions = {}
    signatures = {}
    for m in MODES[::-1] if iteration % 2 else MODES:
        x, obs, seconds = duration(readers[m], raw, is_page)
        versions[m] = summarize(x, obs, seconds)
        queries[m] = x
        if not is_page:
            signatures[m] = view_signature(proc, raw, obs, picker)
            if m == "cpu":
                assert transfer.same(obs.inspection.evidence()) == previous["eye"]
                assert previous["marks"] == versions[m]["proposed"]
                assert choice is None or choice["selected"] == signatures[m]["arm"]
    one, two = queries.values()
    left, right = one.picture(), two.picture()
    if left.size != right.size or left.tobytes() != right.tobytes():
        raise ValueError("Camera changed the page")
    if not is_page and left.tobytes() != reading.ink.photo(raw).tobytes():
        raise ValueError("Lost original photograph")
    limit = prompt.PAGE if is_page else prompt.ASK
    a, b = (prompt.Plane.prepare(proc, x, limit) for x in (left, right))
    if not (a.grid == b.grid and torch.equal(a.values, b.values)):
        raise ArithmeticError("Camera changed input samples")
    if is_page:
        assert c.digest(a.values.numpy().tobytes()) == previous["projection"]
        assert versions["cpu"]["n"] == previous["model_marks"]
    cpu, gpu = (versions[m] for m in MODES)
    v = [x.pop("score") for x in (cpu, gpu)]
    diff = None
    if cpu["positions"] == gpu["positions"]:
        diff = max((abs(p - q) for p, q in zip(*v, strict=True)), default=0.0)
    same = {
        k: cpu[k] == gpu[k]
        for k in ("positions", "words", "geometry", "crops", "proposed")
    }
    same["cuts"] = all(same[k] for k in ("positions", "words", "crops"))
    if not is_page:
        same.update(
            arm=signatures["cpu"]["arm"] == signatures["cuda"]["arm"],
            choice_input=signatures["cpu"]["prompt"] == signatures["cuda"]["prompt"],
        )
    return dict(
        group=group,
        source=c.digest(raw),
        version=versions,
        same=same,
        confidence_delta=diff,
    )


def aggregate(rows):
    groups = {}
    for g in (*frames.s.GROUPS, "scans", "all"):
        seq = [r for r in rows if g == "all" or r["group"] == g]
        n = len(seq)
        assert n
        equal = Counter()
        for r in seq:
            equal.update(r["same"])
        totals = {m: sum(r["version"][m]["seconds"] for r in seq) for m in MODES}
        diff = [r["confidence_delta"] for r in seq if r["confidence_delta"] is not None]
        groups[g] = dict(
            n=n,
            same=equal,
            seconds=totals,
            ratio=totals["cpu"] / totals["cuda"],
            max_confidence=max(diff, default=None),
            without_matching_positions=n - len(diff),
            positions={m: sum(r["version"][m]["n"] for r in seq) for m in MODES},
        )
    return groups


def readers(active):
    assert isinstance(active.camera.eye, DeviceEye)
    return {
        "cuda": active,
        "cpu": api.Reader(
            active.model, camera=print_choice.camera("photo", printed_question.Eye())
        ),
    }


def setup(policy, resolution, budget, phase):
    cv2.setNumThreads(1)
    base = start("line-device-" + phase, budget=budget)
    c.check(RULE, policy)
    c.check(sheets.E / "resolution.json", resolution)
    return base, c.pins(
        [
            RULE,
            sheets.E / "resolution.json",
            "equisymbol/camera_device.py",
            "equisymbol/reading.py",
            "equisymbol/print_choice.py",
            "equisymbol/visual_dialogue/perception.py",
            "equisymbol/visual_dialogue/print_page.py",
            CODE / "compare.py",
            "research/reader_access/resolution.py",
            "research/print_transfer/read.py",
            "models/glyph-stream/follow-ink/fit.json",
            "models/glyph-stream/print-choice/selector.npz",
        ]
    )


def check(policy, resolution):
    if TRIAL.exists():
        raise FileExistsError(TRIAL)
    base, bound = setup(policy, resolution, 20, "trial")
    pictures = list(picture_inputs())
    pictures.append(next(scan_inputs(resolution)))
    selector = print_choice.camera("choice", None).selector
    before = perf_counter()
    with api.open_reader(
        model="page", device="0", replay=True, fast_camera=True
    ) as installed:
        restored = tick() - before
        pair = readers(installed)
        rows = [observe(pair, case, selector, i) for i, case in enumerate(pictures)]
        peak = torch.cuda.max_memory_allocated()
        if len(rows) != 7 or peak > 19 << 30:
            raise ValueError("Failed source preflight")
        c.verify(bound)
        about = installed.model.about
    print(
        "trial",
        c.save(
            TRIAL,
            dict(
                bindings=bound,
                summary=aggregate(rows),
                resolution=resolution,
                rows=rows,
                peak=peak,
                restored_s=restored,
                about=about,
                cost=c.cost(base),
            ),
        ),
    )


def checked_sources(seal):
    info = c.read(transfer.EMIT, seal)
    c.verify(info["bindings"])
    _, sample, images = transfer.inventory(info["source"])
    history = c.consume(
        transfer.OUT / "answers.jsonl.gz", info["files"]["answers.jsonl.gz"]
    )
    with ZipFile(images) as f:
        for (item, choice), verified in zip(sample, history, strict=True):
            assert all(item[k] == verified[k] for k in ("frame", "id", "group", "view"))
            yield item["group"], item, frames.recover(f, item)[0], choice


def run_time(owners, cases, warm, folder):
    samples = []
    counter = Counter()
    for g, r, raw, opt in cases:
        if counter[g] < 8:
            counter[g] += 1
            samples.append((g, r, raw))
    assert len(samples) == 24 and set(counter.values()) == {8}
    order = []
    canonical = {}
    seen = set()
    with ZipFile(folder / "outputs.zip", "x") as z:
        for m in MODES:
            owners[m].read(warm, limit=32).export()
        for turn in range(3):
            for i, (g, row, raw) in enumerate(samples):
                for m in MODES[::-1] if (turn + i) % 2 else MODES:
                    begin = tick()
                    result = owners[m].read(raw, limit=row["limit"])
                    rec, files = result.export()
                    t = tick() - begin
                    for k, p in files.items():
                        assert c.digest(p) == rec["files"][k]
                    trial = responses.archive(z, seen, result.turn.result.answer)
                    assert (
                        trial["packet"] == rec["files"]["answer.eqg"]
                        and trial["marks"] == rec["files"]["decisions.eqg"]
                    )
                    consistent = canonical.setdefault(i, trial) == trial
                    order.append(
                        dict(
                            i=i,
                            g=g,
                            pass_id=turn,
                            device=m,
                            source=row["frame"],
                            limit=row["limit"],
                            seconds=t,
                            reproduced=consistent,
                            **trial,
                        )
                    )
    assert len(order) == 144
    logical = c.rows(folder / "observations.jsonl.gz", order)
    touched = set()
    with ZipFile(folder / "outputs.zip") as z:
        for rec in c.consume(folder / "observations.jsonl.gz", logical):
            responses.replay(z, rec, touched)
    assert seen == touched
    out = {}
    for m in MODES:
        seq = [v for v in order if v["device"] == m]
        passes = [sum(v["seconds"] for v in seq if v["pass_id"] == j) for j in range(3)]
        out[m] = dict(
            seconds=passes,
            median_s=median(passes),
            per_image_pct_s=np.percentile(
                [v["seconds"] for v in seq], [5, 50, 95]
            ).tolist(),
            calls=len(seq),
            reproduced=sum(v["reproduced"] for v in seq),
            decisions=sum(len(v["record"]["feedback"]) for v in seq),
        )
    return out, dict(replies=c.sha(folder / "outputs.zip"), timing=logical)


def eligibility(summary, watch):
    all_rows = summary["all"]
    precise = all(
        v[k] >= 0.99 * r["n"]
        for g, r in summary.items()
        if g != "all"
        for v in (r["same"],)
        for k in ("cuts", "proposed")
    )
    speed = (
        all_rows["ratio"] > 1 and watch["cpu"]["median_s"] > watch["cuda"]["median_s"]
    )
    same = all(r["reproduced"] == r["calls"] for r in watch.values())
    usable = precise and speed and same
    return dict(
        cuts_and_readings=precise,
        faster=speed,
        identical_answers=same,
        photo=usable,
        can_reuse_choice=usable and all_rows["same"]["choice_input"] == 768,
    )


def measure(trial, release):
    spec = c.read(TRIAL, trial)
    c.verify(spec["bindings"])
    resolution = spec["resolution"]
    base, bound = setup(spec["bindings"][str(RULE)], resolution, 20, "production")
    final = WORK / "record"
    if RESULT.exists() or final.exists():
        raise FileExistsError(RESULT)
    WORK.mkdir(exist_ok=True, parents=True)
    items = list(checked_sources(release))
    assert Counter(x[0] for x in items) == dict.fromkeys(frames.s.GROUPS, 256)
    warm = next(picture_inputs())[2]
    selector = print_choice.camera("choice", None).selector
    with TemporaryDirectory(dir=WORK) as tmp:
        folder = Path(tmp) / "record"
        folder.mkdir()
        before = perf_counter()
        with api.open_reader(
            model="page", device="0", replay=True, fast_camera=True
        ) as installed:
            restored = tick() - before
            pair = readers(installed)
            rows = []
            for group in (items, scan_inputs(resolution)):
                for case in group:
                    rows.append(observe(pair, case, selector, len(rows)))
                    if len(rows) % 32 == 0:
                        print(len(rows), round(tick() - before, 2), flush=True)
            assert len(rows) == 852
            summary = aggregate(rows)
            timing, saved = run_time(pair, items, warm, folder)
            saved["views"] = c.rows(folder / "views.jsonl.gz", rows)
            peak = torch.cuda.max_memory_allocated()
            if peak > 19 << 30:
                raise MemoryError("Reader memory exceeded")
            about = installed.model.about
        c.verify(bound)
        folder.rename(final)
    decision = eligibility(summary, timing)
    print(
        c.save(
            RESULT,
            dict(
                bindings=bound,
                trial=trial,
                source=release,
                summary=summary,
                timing=timing,
                decision=decision,
                files=saved,
                peak=peak,
                restored_s=restored,
                about=about,
                cost=c.cost(base),
            ),
        ),
        decision,
    )


if __name__ == "__main__":
    {"trial": check, "measure": measure}[sys.argv[1]](*sys.argv[2:])
