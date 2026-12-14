"""Freeze four terminal tiny readers on identical anonymous pages, before any answer join."""

from __future__ import annotations

from base64 import b64encode
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from itertools import islice
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import torch
from radial import stream_visual_quotation as whole
from radial.stream_glance_reader import Reader
from radial.stream_glance import ARMS
from radial.stream_selection_base import lexicon
from research import train_stream_glance as train, reserve_stream_glance as extra
from research import emit_stream_page_quotation as previous, emit_stream_shaped as foreign
from research import emit_stream_written_controls as transfer
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows

FRESH = "20415eae00fa393e15cd84273440d4eb5ed5669714ea062f226d97cc775516fd"
PAGES = "e57a83b205cd9be26033f1b79321c2df6d464b49e4a4943ff6b6e95d503234e8"
PRIMARY = "ad908bb63f0d7a9870217044a6e93b6ac8d5e6a404201192b33c6424e468c2dc"
SCRIPTS = "22ae40a209d7f5c0c96a467db60595293744782e3421ef44867aabdbe7378b35"
CONTROLS = "b3d774303cd9de8a3b94ad56f8b4b7fdde06a62e500d9b9681cda1a934bf9883"
RESERVED = "27b3d850f27efe77f7365653931e647428a3e9c3f7b13468434fa43b9b042a9f"
REG = "35c99d53b52a42c5476c187a50755f215559d64958cb6daa34173bee2cca2e74"
NEW = extra.PRIVATE / "outputs"
FREEZE = extra.PUBLIC / "freeze.json"
ACTIONS = (*ARMS, "pages")
NAMES = (*ACTIONS, *(k + "-erased" for k in ACTIONS))
FILES = {"answers.zip", "answers.jsonl.gz", *(k + ".logits" for k in NAMES)}
SECTIONS = ("primary", "new", "additional", "transfer")
LENGTHS = (3078, None, 530, 2160)
BATCH = 24
BOUND = (
    *previous.BOUND,
    *train.CODE,
    *train.plan.SCRIPT,
    *extra.FILES,
    foreign.SCRIPT,
    "radial/stream_glance_reader.py",
    "radial/stream_unlabelled_reader.py",
    "radial/stream_edges.py",
    "research/emit_stream_written_controls.py",
    "research/print_stream_shaped.py",
    "research/emit_stream_glance.py",
    "research/stream_exam_kit.py",
)


def source_checks():
    if (
        not __debug__
        or sha(extra.REPORT) != FRESH
        or sha(whole.CARD / "result.json") != PRIMARY
        or sha(foreign.printset.PUBLIC / "result.json") != SCRIPTS
    ):
        raise ValueError("Source mismatch")
    assert sha(transfer.SIGN) == CONTROLS and transfer.sweep.TRANSFER == RESERVED
    assert sha(whole.CARD / "fit-pages.json") == PAGES
    return dict(
        fresh=FRESH,
        pages=PAGES,
        primary=PRIMARY,
        scripts=SCRIPTS,
        roster=read(foreign.printset.PUBLIC / "result.json")["roster"],
        transfer=RESERVED,
        controls=CONTROLS,
    )


def fits(trials):
    pins = trials["fits"]
    if (
        not __debug__
        or list(pins) != list(ARMS)
        or sha(train.REG) != REG
        or train.manifest() != read(train.REG)
    ):
        raise ValueError("All terminal readers required")
    admission = trials["probe"]
    if sha(train.ADMISSION) != admission or not read(train.ADMISSION)["admitted"]:
        raise ValueError("Preflight required")
    values = {}
    for arm, hash_ in pins.items():
        record = train.document("find", arm, hash_, REG, admission)
        assert record["steps"] == 13575 == record["total"]
        if arm != "fresh":
            first = train.document("paint", arm, trials["pretrain"][arm], REG, admission)
            assert (
                record["ancestor"] == trials["pretrain"][arm] and record["field"] == first["final_field"]
            )
        else:
            assert record["ancestor"] is None
        values[arm] = dict(weights=record["weights"], parameters=record["parameters"])
    return dict(
        jobs=REG,
        terminals=trials,
        models=values,
        sources=source_checks(),
        files={f: sha(f) for f in BOUND},
        plan=extra.METHOD,
    )


def queries(section, joint):
    if section == "primary":
        for s in previous.inputs():
            q, p = previous.earlier.cases.case(joint, s)
            yield s["index"], s["view"], q, p
    elif section == "additional":
        release = source_checks()["roster"]
        with ZipFile(foreign.printset.PACKET) as z:
            for s in foreign.printset.inputs(release):
                yield s["index"], "mixed", *foreign.printset.resolve(z, s)
    elif section == "new":
        for s, q, p in extra.read_source(FRESH):
            assert s["panel"] == "current"
            yield s["index"], "mixed", q, p
    elif section == "transfer":
        rows, _ = transfer.study.requests(RESERVED)
        for req in rows:
            for (k, m, e), q, p in transfer.study.trials(joint, req):
                yield f"{req['rank']}/{k}/{m}/{e}", m, q, p
    else:
        raise ValueError(section)


def roster(section, joint):
    n = 0
    for uid, view, q, p in queries(section, joint):
        q, p = q.strip_labels(), p.strip_labels()
        assert len(q) > 0 and len(p) > 0 and (len(q) + len(p) <= 960 or section == "transfer")
        yield (
            dict(
                index=n,
                uid=uid,
                view=view,
                q_pixels=q.fingerprint,
                p_pixels=p.fingerprint,
                sizes=[len(q), len(p)],
                section=section,
            ),
            q,
            p,
        )
        n += 1
    expected = LENGTHS[SECTIONS.index(section)]
    if expected is None:
        expected = sum(r["current"] for r in read(extra.REPORT)["counts"].values())
    assert n == expected, (section, n, expected)


def serialize(answer):
    return struct.pack("<I", len(answer)) + b"".join(extra.body(c) for c in answer.cells)


def emit_row(out, arm, source, z, seen):
    picture = out.visual
    assert len(picture) and picture == picture.strip_labels()
    payload = serialize(picture)
    stamp = sha256(payload).hexdigest()
    if stamp not in seen:
        seen.add(stamp)
        z.writestr(stamp, payload)
    value = dict(
        arm=arm,
        left=out.left,
        right=out.left + len(picture),
        start=out.left,
        length=len(picture),
        sha256=picture.fingerprint,
        picture=picture.fingerprint,
        anonymous=list(range(len(picture))),
        stop="edge",
        rgba=stamp,
        edges=b64encode(out.edges).decode(),
        probability=out.probability,
        runner_up=out.runner_up or 0.0,
    )
    assert transfer.readback(source, value) == picture
    return value


def equal_source(features, baseline):
    for role in ("source", "layout", "sizes"):
        assert torch.equal(getattr(features.page, role), getattr(baseline.page, role))
    assert torch.equal(features.bank, baseline.bank[:, 128:])


def channels(section, rows):
    subset = [j for j, r in enumerate(rows) if r["view"] == "mixed"]
    if section == "transfer":
        assert not subset
    yield "", list(range(len(rows)))
    if subset:
        yield "-erased", subset


def scheduled(row):
    if sum(row["sizes"]) > 960:
        assert row["section"] == "transfer"
        return ()
    active = ACTIONS if row["section"] == "new" else ARMS
    return tuple(k + tag for tag, _ in channels(row["section"], [row]) for k in active)


def groups(data, limit=BATCH):
    it = iter(data)
    while pack := list(islice(it, limit)):
        yield pack


@torch.inference_mode()
def capture(readers, teacher, joint, location):
    saved = set()
    results = []
    counts = Counter()
    timings = Counter()

    def observe(model, pairs, label):
        t = perf_counter()
        features = model.observe(pairs)
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        timings[label] += perf_counter() - t
        return features

    with ExitStack() as stack:
        archive = stack.enter_context(ZipFile(location / "answers.zip", "x", compression=ZIP_DEFLATED))
        files = {a: stack.enter_context((location / (a + ".logits")).open("xb")) for a in NAMES}
        for section in SECTIONS:
            for step, block in enumerate(groups(roster(section, joint))):
                if not step % 12:
                    print(section, step, len(results), counts["actions"], flush=True)
                counts[section] += len(block)
                all_rows = [k | dict(arms={}, scores={}) for k, _, _ in block]
                results.extend(all_rows)
                pack = [(r, q, p) for r, (_, q, p) in zip(all_rows, block, strict=True) if scheduled(r)]
                if not pack:
                    continue
                pairs = [(q, p) for _, q, p in pack]
                rows = [r for r, _, _ in pack]
                measurements = observe(readers["shift"], pairs, "small_camera")
                runs = [(readers, measurements)]
                if section == "new":
                    t = perf_counter()
                    view = teacher.observe(pairs)
                    if measurements.bank.is_cuda:
                        torch.cuda.synchronize()
                    timings["whole_camera"] += perf_counter() - t
                    equal_source(measurements, view)
                    runs.append(({"pages": teacher}, view))
                for models, state in runs:
                    for suffix, indices in channels(section, rows):
                        where = [rows[j] for j in indices]
                        qs = [pairs[j] for j in indices]
                        observed = previous.erased(state, indices) if suffix else state
                        for arm, model in models.items():
                            key = arm + suffix

                            def store(v, scores, observed=observed, where=where, key=key):
                                assert v is observed
                                counts["legal"] += previous.store_logits(key, files[key], where, scores)

                            now = perf_counter()
                            replies = model.choose(qs, observed, record=store)
                            if observed.bank.is_cuda:
                                torch.cuda.synchronize()
                            timings[key] += perf_counter() - now
                            for (_, source), r, reply in zip(qs, where, replies, strict=True):
                                counts[key] += 1
                                counts["actions"] += 1
                                r["arms"][key] = emit_row(reply, key, source, archive, saved)
    for r in results:
        assert set(r["arms"]) == set(r["scores"]) == set(scheduled(r))
    assert sum(len(scheduled(r)) for r in results) == counts["actions"]
    save_rows(location / "answers.jsonl.gz", results)
    assert {p.name for p in location.iterdir()} == FILES
    return dict(
        counts=counts,
        times=timings,
        unique=len(saved),
        replies=len(results),
        files={p.name: sha(p) for p in sorted(location.iterdir())},
        bytes=sum(p.stat().st_size for p in location.iterdir()),
    )


def authenticated(pin):
    if not __debug__ or not pin or not FREEZE.exists() or sha(FREEZE) != pin:
        raise ValueError("Expected independently authenticated release")
    manifest = read(FREEZE)
    if manifest["bindings"] != fits(manifest["bindings"]["terminals"]):
        raise ValueError("Changed bindings")
    hashes = manifest["files"]
    if set(hashes) != FILES or any(sha(NEW / p) != v for p, v in hashes.items()):
        raise ValueError("Changed output")
    data = list(load_rows(NEW / "answers.jsonl.gz", hashes["answers.jsonl.gz"]))
    assert len(data) == manifest["replies"]
    return data, manifest


def main(assets, probe, *pins):
    t = perf_counter()
    if FREEZE.exists() or NEW.exists() or assets != FRESH or len(pins) != 7:
        raise ValueError("Check four terminal fits, three pretrains and source reservation")
    identities = dict(
        probe=probe,
        pretrain=dict(zip(ARMS[:3], pins[:3], strict=True)),
        fits=dict(zip(ARMS, pins[3:], strict=True)),
    )
    torch.set_num_threads(1)
    previous.fit.data.lens.numerical()
    with train.job(0.68) as owner, TemporaryDirectory(dir=extra.PRIVATE) as tmp:
        assert owner.gpus == (0,)
        start = train.energy(owner.gpus)
        binding = fits(identities)
        _, joint = lexicon()
        t0 = perf_counter()
        readers = {a: Reader.load(a, pin, device=owner.device) for a, pin in identities["fits"].items()}
        teacher = whole.load(PAGES, device=owner.device)
        assert teacher.joint is None and teacher.layer.training is False
        torch.cuda.synchronize()
        load_time = perf_counter() - t0
        root = Path(tmp)
        result = capture(readers, teacher, joint, root)
        assert binding == fits(identities)
        result.update(
            bindings=binding,
            begin=start,
            end=train.energy(owner.gpus),
            restore_seconds=load_time,
            cost=previous.fit.resource(t),
        )
        assert result["cost"]["wall_seconds"] < 5400
        root.rename(NEW)
        write(FREEZE, result)
        print(sha(FREEZE), result["counts"], result["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
