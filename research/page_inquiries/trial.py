"""Test memory integrity, editability and input parity exclusively on training prints."""

import os
import sys
from time import perf_counter

import torch

from radial.stream_folio import Glyph, Folio
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from . import runtime as m

p = m.p
train = p.BASE.train
OUT = m.PUBLIC / "trial.json"
ROWS = m.PRIVATE / "trial.gz"


def bind(pin):
    return dict(base=p.bind("bound", pin), kernel=m.code("research/page_inquiries/trial.py"))


def authentic(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Check the training replay digest")
    x = read(OUT)
    assert x["bindings"] == bind(x["bindings"]["base"]["source"])
    assert x["records"] == sha(ROWS)
    return x


def test_interleave(engine, base, left, right, q):
    # Two open handles with the same model. Replaying one must not evict
    # the direction, normalization or evidence owned by the other.
    a = engine.open(left)
    before = a.answer(q)
    packet = a.native.optical.packet.clone()
    b = engine.open(right)
    b.answer(q)
    after = a.answer(q)
    assert torch.equal(packet, a.native.optical.packet)
    assert before.evidence == after.evidence and before.visual == after.visual
    assert (before.left, before.right, before.probability) == (
        after.left,
        after.right,
        after.probability,
    )
    original = a.slice(0, len(a), original=True)
    sign = Glyph(3, 1, bytes.fromhex("264133ff8f8022ffdeb201ff"))
    alternative = a.replace(before.left, sign)
    j = before.left
    assert alternative.slice(j, j + 1).cells == (sign,)
    assert alternative.slice(0, len(a), original=True) == original
    assert alternative.replace(j, None).slice(0, len(a)) == a.slice(0, len(a))
    qa = Folio((sign, sign))
    measured = alternative.observe(qa)
    prior = base.open(left).replace(j, sign).observe(qa)
    assert measured.keys.tolist() == prior.keys.tolist()
    diff = float(abs(measured.structure - prior.structure).max())
    assert diff < 1e-5
    assert torch.equal(packet, a.native.optical.packet)
    return dict(
        interleaved=True,
        edit=True,
        evidence_preserved=True,
        restore=True,
        novel_query_structure=diff,
        original=original.fingerprint,
        marks=len(a),
    )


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
        active = m.actor(base, "retained", "ordinary")
        inputs = list(p.timer.stages.cases())
        assert len(inputs) == 64
        seen = []
        for i, (key, image, q) in enumerate(inputs):
            second = inputs[(i + 2) % len(inputs)][2]
            prompt = (q, second)
            primary, _, _ = m.request("serial", base, base, image, prompt)
            for kind, system in [("open", base), ("retained", active)]:
                out, times, memory = m.request(kind, base, system, image, prompt)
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
                            drift=drift,
                            chop=flags,
                            confidence=conf,
                            memory=memory,
                        )
                    )
            if i % 16 == 15:
                print("tested", i + 1, flush=True)
        controls = test_interleave(active, base, inputs[0][1], inputs[1][1], inputs[0][2])
        torch.cuda.synchronize()
        end = train.energy(owner.gpus)
        assert b == bind(pin)
        ROWS.parent.mkdir(exist_ok=True, parents=True)
        stamp = save_rows(ROWS, seen)
        assert list(load_rows(ROWS, stamp)) == seen
        metrics = {}
        for kind in ("open", "retained"):
            rows = [v for v in seen if v["kind"] == kind]
            metrics[kind] = dict(
                calls=len(rows),
                answers=sum(v["reply"] for v in rows),
                cuts=sum(all(v["chop"].values()) for v in rows),
                max_score=max(v["drift"] for v in rows),
                max_confidence=max(v["confidence"] or 0 for v in rows),
                memory=m.summary([v["memory"].get("device_bytes", 0) for v in rows]),
            )
        cost = train.guard(t)
        assert cost["wall_seconds"] < 7200
        write(
            OUT,
            dict(
                bindings=b,
                records=stamp,
                tests=controls,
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
