"""Fresh restore, physical response and actual first-query attention reconstruction.

Use real BF16 query and key vectors after rotary embedding. Reconstruct the
mathematical softmax in float64. The direct effect excludes changes to the
queries, keys and later blocks. No fused attention kernel is replaced.
"""

from contextlib import ExitStack
import sys
import torch

from equisymbol.visual_dialogue import visual_values as v, ink_writer, network, prompt
from research.ink_prediction import fit as ink, learner, study as old
from research.reading_field import study as device
from research.visual_dialogue import common as c, learn, prepare
from . import study as s, trial


def effect(arm, weights, field, raw, actual):
    """Compute the per-head radii for ONE run. Shape (H,n,D), weights (H,n)."""

    def norm(a):
        return a.flatten(1).norm(dim=1)

    def response(a):
        return norm(torch.bmm(weights[:, None], a))

    def mean(a):
        return a.mean(1).norm(dim=1)

    variable = weights - weights.mean(1, keepdim=True) if arm == "detail" else weights
    direct = response(field)
    observed = response(actual)
    radius = norm(variable) * norm(field)
    rounding = norm(weights) * norm(actual - field)
    tolerance = 1e-10 * (1 + norm(weights) * norm(field))
    assert (direct <= radius + tolerance).all()
    assert (observed <= radius + rounding + tolerance).all()
    if arm == "detail":
        assert (mean(field) <= 1e-10 * (1 + norm(field))).all()
    return torch.stack(
        [
            direct,
            radius,
            rounding,
            observed,
            mean(field),
            mean(raw),
            mean(actual),
            response(actual - field),
            norm(weights - weights.mean(1, keepdim=True)),
            weights.sum(1),
        ],
        dim=1,
    )


@torch.no_grad()
def inspect(trunk, memory, batch, layout):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

    x, pos, _, lengths, _ = batch
    current = {}
    results = []
    locations = layout.index.tolist()
    groups = []
    start = 0
    for n in layout.lengths:
        row, k = divmod(locations[start], layout.width)
        assert k + n <= lengths[row]
        assert locations[start : start + n] == list(
            range(locations[start], locations[start] + n)
        )
        groups.append((slice(start, start + n), row, slice(k, k + n)))
        start += n
    assert start == len(locations)

    def observe(j, loc, x, initial, change, written):
        assert layout is loc and j == len(results)
        t = memory.transforms[j]
        a = x.double() @ t.A.double().T
        if memory.arm == "detail":
            a = torch.cat([f - f.mean(0, keepdim=True) for f in a.split(loc.lengths)])
        current["field"] = a @ t.B.double().T
        current["raw"] = change.double()
        current["actual"] = written.double() - initial.double()

    def measure(attention, args, kwargs, _output):
        q, k = apply_rotary_pos_emb(
            current.pop("q").transpose(1, 2),
            current.pop("k").transpose(1, 2),
            *kwargs["position_embeddings"],
        )
        h, d = q.shape[1], q.shape[-1]
        repeat = h // k.shape[1]
        assert k.shape[1] * d == v.OUT and h == k.shape[1] * repeat
        fields = [
            current.pop(t)
            .view(start, k.shape[1], d)
            .transpose(0, 1)
            .repeat_interleave(repeat, 0)
            for t in ("field", "raw", "actual")
        ]
        w = []
        for i, n in enumerate(lengths):
            query = q[i, :, n - 1 : n].double()
            key = k[i, :, :n].double().repeat_interleave(repeat, 0)
            w.append(
                torch.softmax(
                    (query @ key.transpose(1, 2))[:, 0, :] * attention.scaling, -1
                )
            )
        result = torch.cat(
            [
                effect(memory.arm, w[i][:, col], *(f[:, run] for f in fields))
                for run, i, col in groups
            ],
            0,
        )
        assert result.shape == (h * len(layout.lengths), 10)
        results.append(result)

    with ExitStack() as stack:
        for block in trunk.language_model.layers[-v.BLOCKS :]:
            a = block.self_attn
            for name, layer in [("q", a.q_norm), ("k", a.k_norm)]:

                def save(_module, _args, out, name=name):
                    assert name not in current
                    current[name] = out

                stack.callback(layer.register_forward_hook(save).remove)
            stack.callback(a.register_forward_hook(measure, with_kwargs=True).remove)
        with memory.inject(trunk, layout, observe):
            final = network.complete(trunk, x, pos)
    assert not current and len(results) == v.BLOCKS
    return torch.stack(results).cpu(), final


def physical(net, proc, memory, page):
    text = prompt.Prompt(
        tuple(prompt.script(proc.tokenizer, ["Why do leaves change colour?"], [])), ()
    )

    def issue(request):
        history = []

        def step(t, logits):
            history.append(logits.detach().cpu().clone())

        a = ink_writer.write(net, [request], limit=12, inspect=step)[0].record()
        assert len(history) > 1 and a["shapes"] > 0
        return dict(
            steps=len(history),
            packets=c.digest(c.orjson.dumps(a)),
            logits=learn.digest({"scores": torch.cat(history)}),
        )

    base = issue(text)
    before = issue(page)
    trace = []
    with memory.apply_to(net.model, trace=trace):
        assert base == issue(text) and not trace
        free = issue(page)
    assert len(trace) == 1 and trace[0]["lengths"] == [p.length for p in page.planes]
    assert before["logits"] != free["logits"]
    assert before == issue(page)
    assert not trial.document(net)
    return dict(
        plain=base, original=before, trained=free, trace=trace, unchanged_text=True
    )


@torch.no_grad()
def replay(net, proc, cache, record, spec):
    gpu = net.lm_head.weight.device
    delta = v.read(record["arm"], record["weights"], gpu)
    assert learn.digest(delta.state_dict()) == record["terminal"]
    seq, _ = learner.order(cache.turns)
    i = seq[0][0][0]
    service = physical(net, proc, delta, cache.prompt(cache.turns[i]["student"]))
    assert learner.suffix_only(net) == record["resident_frozen"]
    data = trial.first(spec, cache.turns, gpu)
    tests = []
    images = 0
    for batch, layout in data:
        observed, end = inspect(net.model, delta, batch, layout)
        tests.append(observed)
        images += len(layout.lengths)
        with delta.inject(net.model, layout):
            control = network.complete(net.model, *batch[:2])
        assert torch.equal(control, end)
    assert not trial.document(net)
    a = torch.cat(tests, 1)
    assert a.shape == (v.BLOCKS, images * 32, 10)
    assert torch.isfinite(a).all()
    cols = [
        "direct",
        "radius",
        "rounding_allowance",
        "actual",
        "uniform_real",
        "uniform_fp32",
        "uniform_after_write",
        "effect_of_rounding",
        "attention_contrast",
        "run_mass",
    ]

    def describe(values):
        return {
            k: dict(
                max=float(row.max()), median=float(row.median()), mean=float(row.mean())
            )
            for k, row in zip(cols, values.T, strict=True)
        }

    return dict(
        images=images,
        checks=a.numel() // 10,
        sites=[describe(row) for row in a],
        all_heads=describe(a.flatten(0, 1)),
        measurements=learn.digest({"observed": a.contiguous()}),
        exact=True,
        removed=True,
        physical=service,
    )


def main(arm, pin):
    name = "replay-" + arm
    t = s.begin(name, True)
    record = s.read("fit-" + arm, pin)
    assert record["arm"] == arm
    spec = old.read("prefix", record["prefix"])
    ledger = s.A / ("fit-" + arm + ".jsonl.gz")
    bound = record["bindings"] | s.bind(
        s.path("fit-" + arm),
        s.R / "replay.py",
        s.trained(arm),
        ledger,
        c.M / "ink_writer.py",
        c.M / "surface.py",
    )
    rows = list(c.consume(ledger, record["ledger"]))
    assert ink.summarize(rows) == record["totals"]
    gpu = {}
    with prepare.Planes("fit", old.FIT) as cache:
        ink.audit(rows, learn.plan(cache.turns), cache.turns, "ink")
        with device.restore(old.FOLDER, gpu) as (net, proc):
            prepare.address(proc)
            info = replay(net, proc, cache, record, spec)
    s.publish(
        name,
        t,
        bound,
        arm=arm,
        fit=pin,
        preflight=record["preflight"],
        gpu=gpu,
        passed=True,
        **info,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
