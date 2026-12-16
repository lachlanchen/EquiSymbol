"""Open one training article with the projected subject, then draw with Guided."""

from time import perf_counter
from contextlib import closing
from collections import Counter
from pathlib import Path
import sys

import torch

from research.asking_with_ink import illustrate as original
from research.asking_with_ink import assess as prior
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read
from .train import t, PUBLIC, PRIVATE, QUERY, COUNT, MODEL, sha, write, signed, Subject

located = original.located
VISITS = PRIVATE / "visits.jsonl.gz"
RETURNS = PRIVATE / "issued.jsonl.gz"
FREEZE = PUBLIC / "illustrations.json"
CODE = "research/visual_subjects/library.py"


def binding(fit, guided):
    info = signed(fit)
    links, registry = original.binding(QUERY, guided)
    assert links["reader"] == info["bindings"]["reader"]
    return dict(
        previous=links,
        fit=fit,
        guided=guided,
        code=sha(CODE),
        weights=info["weights"],
        interpreter=links["interpreter"],
    ), registry


def verify(pin):
    d = t.require(FREEZE, pin)
    links, registry = binding(d["bindings"]["fit"], d["bindings"]["guided"])
    assert d["bindings"] == links
    selections = list(load_rows(VISITS, d["visits"]))
    assert len(selections) == 1024 and sha(RETURNS) == d["returns"]
    return d, selections, registry


def restore(b, device):
    old = b["previous"]
    r = t.require(t.READER, old["reader"])
    path = original.student.engine.LOCAL / "guided/writer.safetensors"
    model = original.VisualLanguage.load(
        r["file"], r["weights"], path, old["writer"], arm="shared", device=device
    )
    model.writer.writer.spec = dict(replay=b["interpreter"])
    subject = Subject.load(model.context, MODEL, b["weights"])
    return model, subject


def execute(fit, guided):
    start = perf_counter()
    t.cuda()
    assert not any(p.exists() for p in (VISITS, RETURNS, FREEZE))
    lock, registry = binding(fit, guided)
    source = located.plan.Sources()
    with t.job(0.78) as owner, torch.inference_mode():
        assert owner.world == 1
        initial = t.energy(owner.gpus)
        system, subject = restore(lock, owner.device)
        inventory = system.inventory()
        assert inventory["locked"] and inventory["total"] == 20732233
        inventory.update(boundaries=COUNT, with_subject=inventory["total"] + COUNT)
        storage = read(Path(located.plan.app.BASE))["library"]
        resources = {k: Path(storage[k]).stat().st_size for k in ("file", "pictures")}
        with closing(located.plan.app.library()) as shelf:
            service = original.Library(subject, located.Index(shelf, source.joint), model=system.context)
            log = dict(ready_seconds=perf_counter() - start)
            ledger = save_rows(VISITS, located.project(source, registry, service, log))
        rows = list(load_rows(VISITS, ledger))
        assert len(rows) == 1024
        counts = Counter(v["visit"]["status"] for v in rows)
        print("visits", dict(counts), round(perf_counter() - start, 2), flush=True)
        events = Counter()
        tick = perf_counter()
        targets = original.batches(registry, source, rows, system.writer.writer, events)
        answers = save_rows(RETURNS, targets)
        torch.cuda.synchronize()
        elapsed = perf_counter() - tick
        final = t.energy(owner.gpus)
        audit = Counter()
        for i, (r, c) in enumerate(zip(rows, load_rows(RETURNS, answers), strict=True)):
            assert r["uid"] == c["uid"] == str(i)
            assert r["question"] == c["question"]
            assert c["status"] == r["visit"]["status"] and c["article"] == r["visit"].get("source")
            assert (c["reply"] is not None) == (c["status"] == "found")
            original.old.tally(audit, c["reply"])
        assert events == audit and binding(fit, guided)[0] == lock
        write(
            FREEZE,
            dict(
                bindings=lock,
                visits=ledger,
                returns=answers,
                counts=counts,
                issued=counts["found"],
                reused=0,
                search=log,
                shelf_bytes=resources,
                inventory=inventory,
                events=events,
                writing_seconds=elapsed,
                before=initial,
                after=final,
                cost=t.admission(start),
            ),
        )
        print("terminal", sha(FREEZE), flush=True)


def inspect(doc, visits, registry, events):
    source = original.old.plan.Sources()
    frozen = original.old.pen.visual.Interpreter.load(doc["bindings"]["interpreter"])
    calls = load_rows(RETURNS, doc["returns"])
    requests = original.inputs(source, registry, visits)
    for i, ((request, header), raw) in enumerate(zip(requests, calls, strict=True)):
        assert header == {k: v for k, v in raw.items() if k != "reply"}
        assert (request is None) == (raw["reply"] is None)
        reply = None
        if request is not None:
            reply = prior.official.reader.recover(request, raw["reply"])
            assert original.old.record.write(request.page, reply) == raw["reply"]
        answer = prior.official.reader.inspect(reply, frozen, source.joint.known)
        events.update(
            observations=1,
            actions=answer["actions"],
            cells=answer["cells"],
            generated=answer["emissions"],
            low=answer["low"],
            images=len(answer["images"]),
        )
        events["stop_" + answer["stop"]] += 1
        yield dict(**header, answer=answer)
        if i % 128 == 127:
            print("recovered", i + 1, flush=True)


if __name__ == "__main__":
    execute(*sys.argv[1:])
