"""Test the 44 physical reversals. No answer key is needed."""

from __future__ import annotations
from time import perf_counter
from hashlib import sha256
import sys

import torch
from radial import stream_strip_order as axis
from research import replay_stream_written_state as earlier
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

PUBLIC = earlier.PUBLIC.parent / "direction"
POLICY = "728ba2cf38841a00855b1e49822029d332e87efc69031fcd13aa10b7a1d141cb"
BASIS = "38f8d5652b343424a5d5cb74b8ee377e51bd32e1343068e8e662b9c5674dc995"
RULES = "evidence/stream-v1/theory/strip-order.json"
FILES = (
    "radial/stream_strip_order.py",
    "research/replay_stream_strip_order.py",
    "research/replay_stream_written_state.py",
    "research/formal/StreamStripOrder.lean",
    "tests/test_stream_strip_order.py",
)
RESULT = PUBLIC / "replay.json"
ROWS = PUBLIC / "cases.jsonl.gz"


def check(pin):
    if (
        not __debug__
        or sha(earlier.RESULT) != pin
        or sha(PUBLIC / "design.md") != POLICY
        or sha(RULES) != BASIS
    ):
        raise ValueError("Authenticate the prior experiments, proof and design")
    r = read(earlier.RESULT)
    assert r["analysis"]["permutations"] == dict(events=44, different=44, measured=0, action=0)
    assert all(sha(p) == h for p, h in r["files"].items()) and sha(earlier.TRACES) == r["ledger"]
    spec, registry = earlier.released.live(r["freeze"], verify_weights=True)
    assert spec["fit"] == r["fit"]
    return (
        r,
        registry,
        dict(
            replay=pin,
            freeze=r["freeze"],
            ledger=r["ledger"],
            design=POLICY,
            law=BASIS,
            code={k: sha(k) for k in FILES},
        ),
    )


def interventions(net, trace, answer, source):
    view = earlier.ink.observe(net.camera, [source], earlier.CPU)
    stamps = (view.pixels[..., 128:] * 255).round().byte()
    memory = net.model.encode(*view)
    # The closing event has no visible fragment. A last visible lift can precede it.
    selected = [
        i
        for i, t in enumerate(answer.parts)
        if i + 1 < len(answer.decisions.events)
        and isinstance(t, earlier.ink.Fragment)
        and len(t.cells) >= 4
    ]
    assert selected == [it["index"] for it in trace["permutations"]]
    for saved in trace["permutations"]:
        j = saved["index"]
        back, doc, manifest = earlier.export(answer.parts[: j + 1])
        twin = earlier.permute(back[-1])
        assert back[-1] != twin
        prefix, swapped = back, (*back[:-1], twin)
        event = answer.decisions.events[j]
        a, b = torch.tensor([[event.begin]]), torch.tensor([[event.end]])
        fields = {}
        for key, s in (("uniform", 0), ("forward", 1), ("backward", -1)):
            prior = axis.feedback(net.camera, prefix, earlier.CPU, s)
            altered = axis.feedback(net.camera, swapped, earlier.CPU, s)
            initial = earlier.step.fresh(1, earlier.CPU)
            probe = axis.Prefix(stamps, s).summary(a, b)
            assert torch.equal(probe, prior.ink[:, -1:])
            if not s:
                assert torch.equal(probe, earlier.ink.pen.summarize(stamps, a, b))
            before = earlier.step.append(initial, prior)
            after = earlier.step.append(initial, altered)
            item = earlier.intervene(net.model, memory, before, after)
            if not s:
                assert all(v == saved[k] for k, v in item.items())
            fields[key] = dict(
                item,
                distinguishable_bfloat16=not torch.equal(prior.ink.bfloat16(), altered.ink.bfloat16()),
            )
        yield dict(
            suite=trace["suite"],
            uid=trace["uid"],
            index=j,
            width=len(twin.cells),
            source=trace["source"],
            prefix=sha256(doc).hexdigest(),
            events=sha256(manifest).hexdigest(),
            modes=fields,
        )


def summarize(rows):
    report = {}
    for k in ("uniform", "forward", "backward"):
        values = [r["modes"][k] for r in rows]
        report[k] = dict(
            n=len(values),
            counts={
                f: sum(bool(v[f]) for v in values)
                for f in (
                    "ink",
                    "total_variation",
                    "route",
                    "actual",
                    "pixels",
                    "distinguishable_bfloat16",
                )
            },
            max_tv=max(v["total_variation"] for v in values),
            max_ink=max(v["ink"] for v in values),
            total_changed_pixels=sum(v["pixels"] for v in values),
        )
    return report


@torch.inference_mode()
def main(pin):
    started = perf_counter()
    owner = cpu()
    if RESULT.exists() or ROWS.exists():
        raise FileExistsError(RESULT)
    r, registry, bindings = check(pin)
    net = earlier.ink.Writer.load(r["fit"])
    items = []
    records = load_rows(earlier.TRACES, r["ledger"])
    for i, ((suite, q, _), trace) in enumerate(zip(earlier.registered(registry), records, strict=True)):
        assert (
            q.uid == trace["uid"]
            and suite == trace["suite"]
            and earlier.wire.original(q.page) == trace["source"]
        )
        answer = net.write(q.page, maximum=q.limit)
        assert answer.stop == trace["stop"] and answer.cells.fingerprint == trace["bytes"]
        assert [e.verb for e in answer.decisions.events] == [e["verb"] for e in trace["trace"]]
        items.append((trace, answer, q.page))
        if (i + 1) % 4 == 0:
            print("restored", i + 1, round(perf_counter() - started, 2), flush=True)
    assert len(items) == 34
    rows = [row for block in items for row in interventions(net, *block)]
    assert len(rows) == 44 and bindings == check(pin)[2]
    result = dict(
        bindings=bindings,
        restored=len(items),
        counts=summarize(rows),
        by_suite={
            t: summarize([r for r in rows if r["suite"] == t])
            for t in sorted({v["suite"] for v in rows})
        },
        ledger=save_rows(ROWS, rows),
        cost=receipt(owner, started),
    )
    assert result["cost"]["swap_bytes"] == 0 and result["cost"]["seconds"] < 5400
    write(RESULT, result)
    print(sha(RESULT), result["counts"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
