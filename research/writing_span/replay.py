"""Test causality, output replay and the threshold during an actual mixed batch."""

from collections import Counter
from contextlib import contextmanager
import sys
import torch
from equisymbol.visual_dialogue import (
    network as n,
    reading_gain as g,
    reading_rotation as r,
    writing_span as span,
    ink_writer,
    surface,
)
from research.reading_rotation import study as rot
from research.reading_field import study as d
from research.visual_dialogue import blocks, common as c, learn, prepare
from research.ink_prediction import bank, learner as l, study as old
from . import study as s


class Measurements(span.Line):
    """Use the shipped one-score writer, then run the control on the saved prompt.

    A different output width can change the GPU sum reduction tree. The control
    is never in the primary score operation, even during held generation.
    """

    def __init__(self, plane, weights, control, *, keep_features=False):
        super().__init__(plane, weights, keep_features=True)
        self.control = span.inspect(control)[None]
        self.retain = keep_features

    @contextmanager
    def apply_to(self, trunk):
        with super().apply_to(trunk) as observed:
            yield observed
        if observed.features is None or observed.values.shape[1] != 1:
            raise RuntimeError("Missing final prompt features")
        token = span.scores(observed.features, self.control)
        observed.values = torch.cat((observed.values, token), dim=1)
        if not self.retain:
            observed.features = None


def runtime(net, record, keep=False):
    earlier = rot.read("fit-plane", record["plane"])
    assert record["plane_sha256"] == earlier["weights"]
    assert g.identity(g.snapshot(net.model)) == earlier["base"]
    device = net.lm_head.weight.device
    plane = r.read("plane", digest=earlier["weights"])
    assert learn.digest(plane.state_dict()) == earlier["terminal"]
    a, b = [span.read(k, record["files"][k], device) for k in span.FORECASTS]
    return Measurements(plane.to(device), a, control=b, keep_features=keep)


def digest(t):
    return c.digest(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())


def same(p, q):
    return (
        p.record() == q.record()
        and p.raw == q.raw
        and p.displayed.payload == q.displayed.payload
        and p.decisions == q.decisions
    )


def hooks(model):
    return [
        (id(m), tuple(m._forward_hooks), tuple(m._forward_pre_hooks))
        for m in model.modules()
    ]


@torch.inference_mode()
def audit(net, engine, cache, fit):
    stored = list(c.consume(s.W / "fit.jsonl.gz", fit["ledger"]))
    seq, _ = l.order(cache.turns)
    first = seq[0]
    group = [i for p in first for i in p]
    assert len(stored) == 32768 and len(group) == 16
    device = net.lm_head.weight.device
    layers = g.identity(g.snapshot(net.model))
    stamps = hooks(net)
    changed = 0
    peak = 0.0
    spec = old.read("prefix", fit["prefix"])
    with blocks.reader(
        bank.CACHE / blocks.file(0), spec["blocks"][0]["block"], 0, seq[: blocks.STRIDE]
    ) as f:
        for i, p in enumerate(first):
            args, size, y = bank.prompts(net, cache, p, "student")
            x, _, _, q, _ = bank.load(f, cache.turns, 0, i, p, device)
            assert list(q) == list(size)
            changed_args = dict(args, input_ids=args["input_ids"].clone())
            for j, nq in enumerate(q):
                suffix = changed_args["input_ids"][j, nq : nq + len(y[j]) - 1]
                suffix.copy_((suffix + 1) % surface.CONTENT)
                changed += suffix.numel()
            h = n.encode(net.model, args)
            k = n.encode(net.model, changed_args)
            for j, (nq, who) in enumerate(zip(q, p, strict=True)):
                assert torch.equal(h[j, :nq], k[j, :nq])
                u = x[j, nq - 1]
                assert digest(u) == stored[who]["activation"]
                peak = max(peak, float((u.float() - h[j, nq - 1].float()).abs().max()))
    assert changed > 0
    # Two real prompts in one left-padded batch. The fixed limit is only for this replay.
    req = [cache.prompt(cache.turns[i]["student"]) for i in group[:2]]
    a = ink_writer.write(net, req, None, limit=6)
    b = ink_writer.write(net, req, engine.plane, limit=6)
    mixed = ink_writer.write(net, req, engine, limit=6)
    observed = engine.latest
    gate = observed.report()
    assert all(
        same((q if g0["plane"] else p), r0)
        for p, q, g0, r0 in zip(a, b, gate, mixed, strict=True)
    )
    x = observed.features
    states = span.normalize(x)
    assert torch.equal(span.scores(x, engine.weights[:1])[:, 0], observed.values[:, 0])
    assert torch.equal(span.scores(x, engine.control)[:, 0], observed.values[:, 1])
    legacy = span.scores(x, torch.cat((engine.weights, engine.control), dim=0))
    widths = dict(
        joint=legacy.tolist(),
        separate=observed.values.tolist(),
        maximum_absolute_difference=float((legacy - observed.values).abs().max()),
        changes=int(((legacy > 0.5) != (observed.values > 0.5)).sum()),
        original_replay_identical=torch.equal(legacy[:, 0], observed.values[:, 0]),
    )
    print("reduction", widths, flush=True)
    saved = engine.weights[:1]
    forced = []
    for sign in (1, -1):
        test = torch.cat(
            [sign * (states[0] - states[1]), states.new_tensor([0.5])]
        ).float()
        trial = span.Line(engine.plane, test)
        answers = ink_writer.write(net, req, trial, limit=6)
        pattern = trial.latest.report()
        assert [w["plane"] for w in pattern] == [sign == 1, sign == -1]
        assert all(
            same((q if w["plane"] else p), a1)
            for p, q, w, a1 in zip(a, b, pattern, answers, strict=True)
        )
        forced.append(pattern)
    assert not engine.busy and not engine.plane.in_use
    assert hooks(net) == stamps and g.identity(g.snapshot(net.model)) == layers
    without = span.Line(engine.plane, saved[0])
    again = ink_writer.write(net, req, without, limit=6)
    assert torch.equal(without.latest.values[:, 0], observed.values[:, 0])
    assert all(same(m, z) for m, z in zip(mixed, again, strict=True))
    assert all(
        same(o, z)
        for o, z in zip(a, ink_writer.write(net, req, None, limit=6), strict=True)
    )
    assert hooks(net) == stamps and not without.busy
    return dict(
        group=group,
        changed_future=changed,
        causal_states_equal=True,
        prior_hidden_max_abs=peak,
        two_real_forecasts=gate,
        forced=forced,
        actual=Counter("plane" if z["plane"] else "original" for z in gate),
        marker_sha256=digest(x),
        independent_control=True,
        score_reduction=widths,
        original_failure_trace="d391789f0ed5a0547dc1a70ccf5db64018ec804be9c80ca8b4886ac8d4912acd",
        restored=True,
        matching=True,
    )


def main(pin):
    t = s.begin("replay", True)
    fit = s.read("fit", pin)
    bound = fit["bindings"] | s.bind(
        s.path("fit"),
        s.R / "replay.py",
        *(s.trained(k) for k in span.FORECASTS),
        c.M / "network.py",
        c.M / "ink_writer.py",
        c.R / "learn.py",
        "research/reading_field/study.py",
    )
    gpu = {}
    with prepare.Planes("fit", old.FIT) as cache, d.restore(old.FOLDER, gpu) as (
        net,
        proc,
    ):
        prepare.address(proc)
        l.classifier(net)
        surface.partner()
        engine = runtime(net, fit, True)
        report = audit(net, engine, cache, fit)
    s.publish("replay", t, bound, fit=pin, passed=True, gpu=gpu, checks=report)


if __name__ == "__main__":
    main(*sys.argv[1:])
