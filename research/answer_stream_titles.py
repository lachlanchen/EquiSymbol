"""Regenerate each illustrated answer on its actual retrieved page, with no grade join."""

from __future__ import annotations
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import torch
import cv2

from radial.stream_unified import Model
from research import locate_stream_titles as loc
from research.stream_runtime import job
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write, read
from research.stream_exam_kit import load_rows

section = loc.section
PUB = loc.PUB
LOCAL = loc.PRIVATE
ARMS = section.ARMS
OUT = PUB / "freeze.json"


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unknown writer")
    return PUB / (arm + ".json"), LOCAL / arm


def load_fixed(choices, late, early, procedure):
    info, visits, pages = loc.records(choices)
    bound = section.contract(late, early, procedure)
    fixed = dict(locations=choices, registered=info["design"], script=sha(__file__), contract=bound)
    return fixed, visits, pages


def trial(arm, choices, late, early, procedure):
    start = perf_counter()
    meta, target = path(arm)
    assert __debug__ and not meta.exists() and not target.exists()
    cv2.setNumThreads(1)
    fixed, v, p = load_fixed(choices, late, early, procedure)
    assert torch.cuda.device_count() == 1
    with job(0.75):
        assert "4090" in torch.cuda.get_device_name()
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        clock = perf_counter()
        agent, card = Model.load(section.ASSISTANT, device="cuda", expected=section.NATIVE)
        try:
            pin = fixed["contract"]["fits"][arm]
            if arm == "inherited":
                engine = section.initial.attach(agent, card, pin)
            else:
                engine = section.placement.attach(agent, card, arm, pin)
            assert engine.module.learned == 1357698 and not engine.network.training
            torch.cuda.synchronize()
            setup = perf_counter() - clock
            report = {}
            with TemporaryDirectory(dir=LOCAL) as tmp:
                # Collect only the actual returned articles, in the order they first occur.
                # Use the same symbol feedback and length caps as the placement release.
                tick = perf_counter()
                idx, bank = section.initial.collect(engine.joint, [], p, loc.ASSETS)
                api = section.initial
                vec = api.np.stack([api.normalize(api.luminance(g)) for g in bank])
                vectors = api.features(
                    engine.reader.model, torch.from_numpy(vec), engine.reader.views, cap=256
                )
                torch.cuda.synchronize()
                render = perf_counter() - tick
                answers = []
                for size in (112, 256):
                    items = [
                        i for i, x in enumerate(v) if (x["set"] in ("dev", "test")) == (size == 112)
                    ]
                    queries = [
                        section.Bound(
                            tuple(v[i]["prompt"]),
                            (),
                            tuple(idx[key] for key in p[v[i]["article"]]["bank"]),
                        )
                        for i in items
                    ]
                    calls, stat = api.writer.emit(
                        engine, agent.joint, vectors, queries, items, native=True, length=size
                    )
                    answers.extend(calls)
                    report[str(size)] = stat
                answers.sort(key=lambda a: a["id"])
                assert [r["id"] for r in answers] == list(range(len(v)))
                row = section.save_rows(Path(tmp) / "answers.jsonl.gz", answers)
                cost = api.bound(start)
                assert fixed == load_fixed(choices, late, early, procedure)[0]
                summary = dict(
                    **fixed,
                    writer=arm,
                    assets=row,
                    observations=len(v),
                    reused=0,
                    gallery=len(bank),
                    load=setup,
                    physical_seconds=render,
                    batches=report,
                    cost=cost,
                )
                Path(tmp).rename(target)
            write(meta, summary)
        finally:
            agent.close()
    print("completed", arm, sha(meta), cost, flush=True)


def rows(arm, pin, fixed):
    f, folder = path(arm)
    if not pin or sha(f) != pin:
        raise ValueError("Missing answer release")
    log = read(f)
    assert log["writer"] == arm and all(log[k] == v for k, v in fixed.items())
    ledger = list(load_rows(folder / "answers.jsonl.gz", log["assets"]))
    assert [r["id"] for r in ledger] == list(range(loc.qs.NEW + loc.qs.OLD))
    assert log["observations"] == len(ledger) and not log["reused"]
    assert all(r["stop"] in ("capacity", "eos", "cap") for r in ledger)
    return ledger


def verify_calls(fixed, pins):
    if set(pins) != set(ARMS):
        raise ValueError("Require all three writers")
    return {arm: rows(arm, pins[arm], fixed) for arm in ARMS}


def seal(choices, late, early, procedure, *outputs):
    t = perf_counter()
    cg = cpu()
    assert __debug__ and not OUT.exists()
    fixed, visits, pages = load_fixed(choices, late, early, procedure)
    pins = dict(zip(ARMS, outputs, strict=True))
    ledger = verify_calls(fixed, pins)
    write(
        OUT,
        dict(
            **fixed,
            outputs=pins,
            questions=len(visits),
            pages=len(pages),
            replies=sum(map(len, ledger.values())),
            cost=receipt(cg, t),
        ),
    )
    print("sealed", sha(OUT), flush=True)


def verified(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Unexpected closure")
    obj = read(OUT)
    learned = obj["contract"]
    fixed, visits, pages = load_fixed(
        obj["locations"], learned["fits"]["late"], learned["fits"]["early"], learned["procedure"]
    )
    assert all(obj[k] == v for k, v in fixed.items())
    records = verify_calls(fixed, obj["outputs"])
    assert obj["questions"] == len(visits) and obj["pages"] == len(pages)
    assert obj["replies"] == sum(map(len, records.values()))
    return visits, pages, records


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal(*sys.argv[2:])
    else:
        with torch.inference_mode():
            trial(*sys.argv[1:])
