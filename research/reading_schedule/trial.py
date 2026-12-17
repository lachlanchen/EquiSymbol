"""Test memory integrity, editability and input parity exclusively on training prints."""

import os
import sys
from time import perf_counter

import torch

from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.page_inquiries import runtime as m, trial as prior, observe as sessions
from equisymbol.reading_schedule import Schedule
from pathlib import Path

PUBLIC = Path("evidence/stream-v1/reading-schedule")
PRIVATE = Path(".local/stream-v1/reading-schedule")
RULE = "0c1e8f911e1444bf32d39d0ae5e76b029de120a6fb77f5b72a5dec75bb4d2a6a"

p = m.p
train = p.BASE.train
OUT = PUBLIC / "trial.json"
ROWS = PRIVATE / "trial.gz"


def bind(pin):
    assert sha(PUBLIC / "protocol.md") == RULE
    return dict(
        base=p.bind("bound", pin),
        rule=RULE,
        kernel=m.code(
            "equisymbol/reading_schedule.py",
            "equisymbol/line_packing.py",
            "research/page_inquiries/trial.py",
            "research/page_inquiries/observe.py",
            "research/reading_schedule/trial.py",
            "research/reading_schedule/test_order.py",
        ),
    )


def authentic(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Check the training replay digest")
    x = read(OUT)
    assert x["bindings"] == bind(x["bindings"]["base"]["source"])
    assert x["records"] == sha(ROWS)
    return x


@torch.inference_mode()
def main(pin):
    if OUT.exists() or ROWS.exists():
        raise FileExistsError("Preserve original observations")
    t = perf_counter()
    train.bounds(20, True)
    p.BASE.numerical()
    b = bind(pin)
    with train.job(0.77) as owner:
        assert owner.world == 1
        start = train.energy(owner.gpus)
        base = p.open_reader("bound", owner.device)
        active = Schedule(base)
        inputs = list(p.timer.stages.cases())
        assert len(inputs) == 64
        seen = []
        for i, (key, image, q) in enumerate(inputs):
            second = inputs[(i + 2) % len(inputs)][2]
            prompt = (q, second)
            primary, _, _ = m.request("serial", base, base, image, prompt)
            for kind, system in [("retained", active)]:
                out, times, memory = m.request(kind, base, system, image, prompt)
                again, _, _ = m.request(kind, base, system, image, prompt)
                for slot, (old, new) in enumerate(zip(primary, out, strict=True)):
                    same, drift = p.focus.compare(old.record(), new.record())
                    flags, conf = p.focus.field_pair(old.source, new.source)
                    seen.append(
                        dict(
                            session=i,
                            format=key[0],
                            index=key[1],
                            slot=slot,
                            kind=kind,
                            clock=times,
                            source=m.digest(image),
                            question=m.digest(prompt[slot].encode()),
                            status=new.reply["error"],
                            original=m.fingerprint(old.record()),
                            candidate=m.fingerprint(new.record()),
                            reply=same,
                            repeat=sessions.pack(new) == sessions.pack(again[slot]),
                            drift=drift,
                            chop=flags,
                            confidence=conf,
                            memory=memory,
                        )
                    )
            if i % 16 == 15:
                print("tested", i + 1, flush=True)
        controls = prior.test_interleave(active, base, inputs[0][1], inputs[1][1], inputs[0][2])
        torch.cuda.synchronize()
        end = train.energy(owner.gpus)
        assert b == bind(pin)
        ROWS.parent.mkdir(exist_ok=True, parents=True)
        stamp = save_rows(ROWS, seen)
        assert list(load_rows(ROWS, stamp)) == seen
        metrics = {}
        for kind in ("retained",):
            rows = [v for v in seen if v["kind"] == kind]
            metrics[kind] = dict(
                calls=len(rows),
                repeat=sum(v["repeat"] for v in rows),
                answers=sum(v["reply"] for v in rows),
                cuts=sum(all(v["chop"].values()) for v in rows),
                max_score=max(v["drift"] for v in rows),
                max_confidence=max(v["confidence"] or 0 for v in rows),
                memory=m.summary([v["memory"].get("device_bytes", 0) for v in rows]),
            )
        cost = train.guard(t)
        assert cost["wall_seconds"] < 3600 and cost["allocated"] < 19 * 2**30
        accepted = all(metrics["retained"][k] == 128 for k in ("calls", "answers", "cuts", "repeat"))
        write(
            OUT,
            dict(
                bindings=b,
                records=stamp,
                tests=controls,
                admitted=accepted,
                prepared_bytes=active.prepared_bytes,
                comparisons=metrics,
                model=base.inventory(),
                buffers=active.host_bytes,
                routes=dict(active.routes),
                before=start,
                after=end,
                cost=cost,
            ),
        )
        print("terminal", metrics, sha(OUT), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
