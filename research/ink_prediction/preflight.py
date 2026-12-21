"""Reject incompatible alphabets, split points, gradients and large real batches before fitting."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import torch

from equisymbol.visual_dialogue import (
    ink_prediction as k,
    ink_writer,
    network as n,
    prompt,
    surface,
)
from research.reading_field import study as d
from research.visual_dialogue import common as c, features, learn, prepare, blocks
from . import learner as l, bank, study as s


def bindings():
    return s.bind(
        *(
            s.R / (key + ".py")
            for key in ("learner", "fit", "bank", "preflight", "sources", "edition")
        ),
        *(
            s.M / (key + ".py")
            for key in (
                "ink_prediction",
                "ink_writer",
                "network",
                "surface",
                "prompt",
                "ink",
            )
        ),
        *(
            c.R / (key + ".py")
            for key in ("learn", "features", "fit", "blocks", "responses", "prepare")
        ),
        "research/reading_field/study.py",
        "research/follow_ink/machine.py",
        "research/stream_runtime.py",
        "radial/stream_visible_law.py",
        "radial/stream_tape.py",
        "research/formal/InkPrediction.lean",
        "tests/test_ink_prediction.py",
        "tests/test_ink_prediction_learner.py",
    )


def real_gradient(net, state):
    """Check the complete legal alphabet, projections and both prefix organizations."""
    x, pos, teacher, q, labels = state
    with torch.no_grad():
        st = l.select(n.complete(net.model, x, pos), q, labels)
        z = l.logits(l.classifier(net), st[0][:6]).double()
        p = l.logits(net.lm_head, teacher[:6]).double()
    y = st[1][:6]
    assert len(z) == 6 and z.shape == (6, 151645) and not torch.equal(z, p)
    scores = {}
    for arm in s.TRAINED:
        a = l.hierarchy(arm, z.device)
        sample = z.detach().requires_grad_(True)
        loss = k.conditional(sample, p, y, a)
        grad = torch.autograd.grad(loss.sum(), sample)[0]
        pred, v = k.values_and_gradient(z, p, y, a)
        est = pred["ce"] + (0.0 if a is None else pred["levels"].mean(1))
        error = (est - loss).detach().abs().max().item()
        drift = (v - grad).abs().max().item()
        normal = v.sum(1).abs().max().item()
        if not (error < 1e-11 and drift < 1e-11 and normal < 1e-11):
            raise ArithmeticError("Discrepancy with direct differentiation")
        scores[arm] = dict(
            values=error, derivative=drift, zero_sum=normal, entries=v.numel()
        )
    return scores


@torch.no_grad()
def teacher_history(net, cache, group, state):
    args, q, y = bank.prompts(net, cache, group, "teacher")
    expected = state[2]
    ids = args["input_ids"]
    for i, (end, seq) in enumerate(zip(q, y, strict=True)):
        assert ids[i, end : end + len(seq) - 1].tolist() == seq[:-1]
        # Swap all tokens starting at a site halfway through the answer.
        # Previous positions, including the prediction of the first changed
        # token itself, must remain bit-identical.
        tail = ids[i, end + (len(seq) - 1) // 2 : end + len(seq) - 1]
        tail.copy_((tail + 37) % prompt.PAD)
    other = l.select(n.full(net.model, args).last_hidden_state, q, y)[0]
    total = off = 0
    for seq in y:
        m = (len(seq) - 1) // 2 + 1
        assert torch.equal(expected[off : off + m], other[off : off + m])
        total += m
        off += len(seq)
    return total


@torch.inference_mode()
def writing(net, delta, cache, group):
    ids = list(group[:2])
    requests = [cache.prompt(cache.turns[i]["student"]) for i in ids]
    args, _, _ = prompt.batch(net.model, requests, device=net.device, pad_left=True)
    # Check rank and dtype at the input to the real untied head as well
    # as every output logit. Compare the two projections on the SAME input.
    import hashlib

    def digest(x):
        return hashlib.sha256(
            x.contiguous().cpu().view(torch.uint8).numpy().tobytes()
        ).hexdigest()

    states = []

    def snapshot(layer, args):
        z = args[0]
        if len(states) < 2:
            states.append((list(z.size()), list(z.stride()), digest(z)))
        if len(states) == 1:
            states.append(torch.nn.functional.linear(z[:, 0], layer.weight).float())

    handle = net.lm_head.register_forward_pre_hook(snapshot)
    expected = net(**args, use_cache=True, logits_to_keep=1).logits[:, -1].detach()
    collapsed = states.pop()

    def compare(x):
        return dict(
            sha=digest(x),
            n=int((expected.float() != x).sum()),
            max_error=(x - expected.float()).abs().max().item(),
            same_winner=torch.equal(expected.argmax(1), x.argmax(1)),
        )

    measures = dict(native=compare(expected.float()), rank_two=compare(collapsed))
    del collapsed

    def check(turn, x):
        if not turn:
            handle.remove()
            measures.update(inputs=states, rank_three=compare(x))
            print("classifier", measures, flush=True)
            assert len(states) == 2 and states[0] == states[1]
            assert torch.equal(expected.float(), x)

    marks = []
    out = ink_writer.write(
        net,
        requests,
        delta,
        limit=32,
        before_feedback=lambda i, t, a: marks.append((i, t, a)),
        inspect=check,
    )
    assert len(marks) == sum(len(a.feedback) for a in out)
    for i, a in enumerate(out):
        assert [stroke for j, t, stroke in marks if i == j] == list(a.decisions)
    return measures, [
        dict(
            row=i,
            steps=len(a.feedback),
            stop=a.stop,
            raw=a.raw.fingerprint,
            shown=a.displayed.ink.fingerprint,
        )
        for i, a in zip(ids, out, strict=True)
    ]


def trial(net, cache, seq, stats):
    gpu = net.device
    initial, optimizer = learn.initialization(net.model)
    del optimizer
    digest = learn.digest(initial.state_dict())
    count = sum(p.numel() for p in initial.parameters())
    assert initial.begin == 26 and initial.rank == 32 and n.SCALE == 1.0
    selected = list(dict.fromkeys([0, *[t for t, j in stats["maxima"].values()]]))
    names = list(dict.fromkeys([(0, 0), *map(tuple, stats["maxima"].values())]))
    check = []
    grads = None
    with TemporaryDirectory(dir=bank.private()) as tmp:
        records = {}
        for t in selected:
            tensors = {}
            for j, group in enumerate(seq[t]):
                state = bank.capture(net, cache, group)
                if (t, j) in names:
                    par = features.equivalence(net.model, initial, cache, group, state)
                    total = teacher_history(net, cache, group, state)
                    check.append(dict(t=t, j=j, teacher_positions=total, **par))
                    if grads is None:
                        grads = real_gradient(net, state)
                bank.add(tensors, t, j, group, state)
                del state
            file = Path(tmp) / f"{t}.safetensors"
            records[t] = blocks.export(file, tensors, t, seq[t : t + 1])
            del tensors
            with blocks.reader(file, records[t], t, seq[t : t + 1]) as fd:
                for j, group in enumerate(seq[t]):
                    state = bank.capture(net, cache, group)
                    got = bank.load(fd, cache.turns, t, j, group, gpu)
                    assert all(
                        torch.equal(a, b)
                        for a, b in zip(state[:3], got[:3], strict=True)
                    )
                    assert state[3:] == got[3:]
                    del state, got
            print("checked", t, "prefix", records[t]["bytes"], flush=True)
        head_check, free = writing(net, initial, cache, seq[0][0])
        del initial
        resident = l.suffix_only(net)
        discarded = {}
        levels = {}
        for arm in s.TRAINED:
            # Reset optimizer, parameters and seed before each trial. The
            # device is explicit because early layers now have no storage.
            torch.manual_seed(c.SEED)
            delta = n.Update(net.model).to(gpu)
            op = torch.optim.AdamW(
                delta.parameters(),
                lr=learn.rate(1),
                betas=(0.9, 0.95),
                weight_decay=0.01,
                fused=True,
            )
            assert learn.digest(delta.state_dict()) == digest
            g = l.hierarchy(arm, gpu)
            levels[arm] = l.describe(g)
            rows = []
            for t in selected:
                with blocks.reader(
                    Path(tmp) / f"{t}.safetensors", records[t], t, seq[t : t + 1]
                ) as fd:
                    stream = (
                        bank.load(fd, cache.turns, t, j, group, gpu)
                        for j, group in enumerate(seq[t])
                    )
                    row = l.step(net, delta, op, stream, g, len(rows) + 1)
                    assert row["norm"] > 0
                    rows.append(dict(batch=t, **row))
            final = learn.digest(delta.state_dict())
            assert final != digest and all(
                v["exp_avg"].dtype == torch.float32 for v in op.state.values()
            )
            discarded[arm] = dict(steps=rows, state=final)
            del op, delta, g
            print(
                "discard",
                arm,
                len(rows),
                torch.cuda.max_memory_allocated() >> 20,
                flush=True,
            )
        assert len({k["state"] for k in discarded.values()}) == 3
        assert levels["ink"]["depth"] == levels["shuffle"]["depth"]
        for a, b in zip(
            levels["ink"]["groups"], levels["shuffle"]["groups"], strict=True
        ):
            assert a["sizes"] == b["sizes"] and a["labels"] != b["labels"]
        return dict(
            parameters=count,
            initial=digest,
            resident_frozen=resident,
            groups=levels,
            checks=check,
            discarded=discarded,
            archive=list(records.values()),
            gradient=grads,
            projection=head_check,
            free=free,
        )


def main(pin, proof):
    name = "preflight"
    start = s.begin(name, cuda=True)
    src = s.read("sources", pin)
    c.check(s.path("proof"), proof)
    bound = (
        bindings()
        | src["bindings"]
        | {str(s.path("sources")): pin, str(s.path("proof")): proof}
    )
    gpu = {}
    with prepare.Planes("fit", s.FIT) as cache:
        order, stats = l.order(cache.turns)
        assert stats == src["prior"]["order"]
        with d.restore(s.FOLDER, gpu) as (net, proc):
            prepare.address(proc)
            assert not any(p.requires_grad for p in net.parameters())
            assert surface.partner().count == 151645
            report = trial(net, cache, order, stats)
    s.publish(
        name, start, bound, passed=True, gpu=gpu, sources=pin, order=stats, **report
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
