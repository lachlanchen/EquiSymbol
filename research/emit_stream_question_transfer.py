"""Record all five visual selections. A shared downstream author conditions only on the returned page and question."""

from __future__ import annotations
import os
import sys
import time
import torch
from radial import stream_boundary as boundary, stream_transferred as transferred
from research import emit_stream_spot as first, emit_stream_phrase as varied
from research.stream_question_transfer import HOME, PUB, PANEL, inputs, h, ILLUSTRATED as FULL
from research.stream_boundary_panel import reader, INDEX
from research.stream_legend import read, write, sha
from research.train_stream_question_transfer import valid
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.stream_exam_kit import load_rows, save_rows
from research.train_stream_boundaries import valid as previous
from research.stream_teacher_frames import SELECTION
from research.stream_transfer_books import ARMS as MATCH

BASELINE = "ea7e1d0d0d86b1e5d72979c1073666312484ea47f2d55ecfe71eaedbd7f3794d"
PRIOR = "6f0543dec21263bd6c3dbed758dac7b3a10e7fbc70e7eb42ab2938b9570fc70a"
ARMS = ("spell", "varied", "boundary", *MATCH)
FREEZE = PUB / "freeze.json"
CODE = [
    "research/emit_stream_question_transfer.py",
    "research/stream_question_transfer.py",
    "research/emit_stream_phrase.py",
    "research/emit_stream_spot.py",
    "research/emit_stream_illustrated.py",
    "research/train_stream_boundaries.py",
    "research/train_stream_question_transfer.py",
    "radial/stream_spot.py",
    "radial/stream_phrases.py",
    "radial/stream_boundary.py",
    "radial/stream_transferred.py",
    "radial/stream_indication.py",
    "radial/stream_illustrated_writer.py",
]


def settings(panel, fit):
    assert __debug__ and SELECTION == panel and sha(PANEL) == panel
    meta = valid(fit)
    assert meta["parameters"] == previous(PRIOR)["params"] == varied.valid(BASELINE)["params"]
    writer = first.settings(first.OLD, first.AUTH, first.BASE)
    return dict(
        panel=panel,
        fit=fit,
        old=BASELINE,
        prior=PRIOR,
        writer=writer,
        files={p: sha(p) for p in CODE},
        indices={k: read(INDEX / (k + ".json"))["index"] for k in ["fit", "test"]},
    )


def respond(a, writer, models, q, tag):
    issued = {}
    visit = {}
    cache = {}
    cost = {}
    for arm in ARMS:
        t = time.perf_counter()
        visit[arm] = (writer if arm == "spell" else models[arm]).consult(q)
        cost[arm] = time.perf_counter() - t
    for k, item in visit.items():
        page = item.page
        found = page.head if page else None
        r = dict(
            call=item.title.trace(True),
            title=first.wire(a.joint, item.title.result.visual),
            literal=item.literal,
            found=found,
            entry=h(page.text()) if page else None,
        )
        if tag["route"] in FULL:
            if found in cache:
                r.update(reuse=cache[found])
            else:
                start = time.perf_counter()
                reply = writer.write(q, item)
                dt = time.perf_counter() - start
                out = first.store(a, reply)
                trace = out.pop("trace")
                assert trace["call"] == r["call"] and out.pop("title") == r["title"]
                r.update(reply={**out, **{s: trace[s] for s in ("illustrations", "answer")}}, seconds=dt)
                cache[found] = k
        issued[k] = r

    return dict(results=issued, cost=cost)


def query(a, writer, models, row):
    tag = row["tag"]
    t = time.perf_counter()
    q = first.intake(a, tag, row["body"])
    captured = first.capture(q)
    dt = time.perf_counter() - t
    streams = [first.wire(a.joint, q.query.folio)]
    if q.question is not None:
        streams.append(first.wire(a.joint, q.seen.folio))
    result = respond(a, writer, models, q, tag)
    return dict(tag=tag, camera=dt, source=captured, streams=streams, **result)


def location(i):
    path = HOME / "records" / f"{i:04d}.jsonl.gz"
    return path, path.with_suffix(".seal")


def restore_row(i, tag, binding, stamp):
    file, mark = location(i)
    assert sha(mark) == stamp
    rec = read(mark)
    assert rec["tag"] == tag and rec["binding"] == binding and rec["owner"]
    (v,) = load_rows(file, rec["rows"])
    route = tag["route"]
    assert v["tag"] == tag and tuple(v["results"]) == ARMS
    for k, y in v["results"].items():
        if route in FULL:
            if "reuse" in y:
                key = y["reuse"]
                before = v["results"][key]
                assert ARMS.index(key) < ARMS.index(k) and "reply" in before and "reply" not in y
                assert before["found"] == y["found"] and before["entry"] == y["entry"]
            else:
                assert y["reply"]["answer"] and y["reply"]["visual"]
        else:
            assert not {"reply", "reuse"}.intersection(y)

    return v


def main(panel, fit):
    if FREEZE.exists() or not __debug__:
        raise ValueError("Already sealed or missing checks")
    t = time.perf_counter()
    cfg = settings(panel, fit)
    pin = h(str(sorted(cfg.items())))
    tasks = inputs(panel)
    source = read(PANEL)
    owner = os.environ["INVOCATION_ID"]
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    with job(0.75) as gpu:
        assert gpu.world == 1 and "4090" in torch.cuda.get_device_name()
        a, card = first.Model.load(
            first.DEPLOY, device=gpu.device, expected=cfg["writer"]["parent"]["card"]
        )
        outputs = []
        home = a.model.shelf
        try:
            author = first.Illustrator.attach(a, card, first.AUTH)
            models = {
                "varied": first.Reader(author, varied.restore(BASELINE, device=gpu.device)),
                "boundary": first.Reader(author, boundary.restore(PRIOR, device=gpu.device)),
            }
            for k in MATCH:
                models[k] = first.Reader(author, transferred.restore(fit, arm=k, device=gpu.device))
            with reader("test", pictures=False) as test:
                indices = dict(fit=home, test=test)
                assert {k: s.identity for k, s in indices.items()} == cfg["indices"]
                for i, (row, m) in enumerate(zip(tasks, source["cases"], strict=True)):
                    tag = row["tag"]
                    a.model.shelf = indices[m["index"]]
                    f, record = location(i)
                    if not record.exists():
                        v = query(a, author, models, row)
                        f.parent.mkdir(parents=True, exist_ok=True)
                        write(record, dict(binding=pin, tag=tag, rows=save_rows(f, [v]), owner=owner))
                    stamp = sha(record)
                    restore_row(i, tag, pin, stamp)
                    outputs.append(stamp)
                    if i in (0, 1, 255, 256, 542, 798, 799) or (i + 1) % 50 == 0:
                        print(
                            "emitted", i + 1, len(tasks), round(time.perf_counter() - t, 2), flush=True
                        )
        finally:
            a.model.shelf = home
            a.close()
        bill = resources(t)
        assert not bill["swap"] and bill["allocated"] <= 19 * 2**30 and settings(panel, fit) == cfg
        write(FREEZE, dict(settings=cfg, digest=pin, owner=owner, cost=bill, files=outputs))
        print("sealed", sha(FREEZE), bill, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
