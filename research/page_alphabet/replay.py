"""Use a fresh model, compare cached states, and replay real FIT strokes."""

import sys
from zipfile import ZipFile
import torch
from safetensors.torch import load_file
from equisymbol.visual_dialogue import (
    page_alphabet as p,
    inline,
    library,
    volume,
    prompt,
    network,
)
from research.inline_glyphs import choose, prepare as fit, traces
from research.reading_rotation import precision
from research.reading_field import study as d
from research.visual_dialogue import common as c, learn as base, prepare, blocks
from . import study as s, learn, prefix, project


def restore(net, mode, spec):
    if spec["mode"] != mode:
        raise ValueError("Different writer")
    weights = load_file(c.check(s.weights(mode), spec["weights"]))
    assert base.digest(weights) == spec["terminal"]
    writer = p.Writer(net, mode)
    writer.load_state_dict(weights, strict=True)
    assert sum(a.numel() for a in writer.parameters()) == spec["trainable"]
    return writer.eval().requires_grad_(False).to(net.lm_head.weight.device)


def drift(a, b):
    x = a.float()
    return dict(
        max_abs=float((x - b.float()).abs().max()),
        relative=float((x - b.float()).norm() / x.norm()),
        exact=torch.equal(a, b),
    )


@torch.no_grad()
def teacher(net, writer, cache, spec):
    seq, order = project.order(cache.turns)
    assert order == spec["order"]
    geo = list(
        c.consume(s.W / "geometry.jsonl.gz", s.read("data", spec["data"])["geometry"])
    )
    group = seq[0][0]
    with blocks.reader(
        s.CACHE / blocks.file(0), spec["blocks"][0]["block"], 0, seq[: blocks.STRIDE]
    ) as fd:
        x, pos, page, starts, rows = learn.cached(
            fd, 0, 0, group, cache.turns, net.lm_head.weight.device
        )
    batch, geometry, y = prefix.layout(cache, group, geo)
    args, _, _ = prompt.batch(net.model, batch, device=x.device, completion=y, pad_to=8)
    codes = learn.frame(writer, rows, page)
    route = p.Session(writer, geometry)
    with writer.active(net.model):
        shown = p.enter(x, args["input_ids"], codes, writer.ids)
        cached = network.complete(net.model, shown, pos)
        with route.route(net.model, args["input_ids"]):
            actual = network.full(net.model, args).last_hidden_state
    if not torch.equal(actual, cached) or not torch.equal(route.codes, codes):
        raise ArithmeticError("Full causal and cached suffix disagree")
    return dict(
        positions=len(x) * x.shape[1],
        state=drift(cached, actual),
        code=drift(codes, route.codes),
    )


@torch.inference_mode()
def steps(net, writer, proc, job, out):
    q, page, table = job
    ask = inline.query(proc, q, page)
    geom = [p.Geometry.measure(ask, table)]
    device = net.lm_head.weight.device
    args, start, _ = prompt.batch(net.model, [ask], device=device, pad_left=True)
    full, _, _ = prompt.batch(
        net.model, [ask], device=device, completion=[out.feedback]
    )
    joint = p.Session(writer, geom)
    single = p.Session(writer, geom)
    cache = None
    pen = inline.Pen(table, ids=writer.ids)
    raw = []
    counts = torch.tensor([len(table.rows)], device=device)
    with writer.active(net.model):
        with joint.route(net.model, full["input_ids"]):
            hidden = network.full(net.model, full).last_hidden_state[:, start[0] - 1 :]
        for action in out.feedback:
            with single.route(net.model, args["input_ids"]):
                trace = net.model(**args, past_key_values=cache, use_cache=True)
            cache = trace.past_key_values
            value = trace.last_hidden_state[:, -1]
            raw.append(value)
            z = writer.readout(net.lm_head, value, counts, single.codes)[0]
            # Numerical conservation on the actual full readout.
            split = inline.scores(
                net.lm_head(value), writer.switch(value), counts, "split", writer.ids
            )[0]
            if not torch.allclose(
                z.logsumexp(0), split.logsumexp(0), atol=2e-5, rtol=0
            ):
                raise ArithmeticError("Lost action mass")
            seen = pen.step(z.cpu().numpy())
            if seen != action:
                raise ArithmeticError("Different stroke feedback")
            args = network.next_input(
                args["attention_mask"],
                args["position_ids"],
                torch.tensor([[seen]], device=device),
            )
    assert pen.finish().packet.payload == out.packet.payload
    r = drift(torch.cat(raw, dim=0), hidden[0])
    changes = (
        drift(single.codes, joint.codes)
        if single.codes.abs().max() > 0
        else dict(exact=True, max_abs=0.0, relative=0.0)
    )
    # A different attention shape can round a prefix or query in BF16.
    if not r["relative"] < 0.15 or not changes["max_abs"] < 0.01:
        raise ArithmeticError((r, changes))
    return dict(states=r, codes=changes, decisions=len(raw), strokes=True)


def main(mode, pin):
    precision.fixed()
    name = "replay-" + mode
    start = s.begin(name, True)
    check = s.read("fit-" + mode, pin)
    spec = s.read("prefix", check["prefix"])
    bound = check["bindings"] | s.bind(
        s.path("fit-" + mode),
        s.R / "replay.py",
        "research/visual_dialogue/responses.py",
        "research/visual_library/ledger.py",
        s.A / "proof.json",
        s.A / "theory.md",
        "research/formal/PageFrame.lean",
    )
    proof = c.read(s.A / "proof.json")["modules"]["research/formal/PageFrame.lean"]
    assert proof["count"] == 14
    c.check("research/formal/PageFrame.lean", proof["source"])
    ledger = list(c.consume(s.W / f"{mode}.jsonl.gz", check["ledger"]))
    assert len(ledger) == 768 and sum(r["pictures"] for r in ledger) == 13824
    src = choose.source(s.REQUESTS, "fit")
    fixed = [
        next(i for i, r in enumerate(src) if r["pool"] == kind)
        for kind in choose.DOMAINS
    ]
    gpu = {}
    reports = []
    zf = s.W / f"fit-{mode}.zip"
    seen = set()
    with volume.library() as book, fit.Data(s.PLANES) as cache, d.restore(
        "8b", gpu
    ) as (net, proc):
        prepare.address(proc)
        writer = restore(net, mode, check)
        inspected = teacher(net, writer, cache, spec)
        examples = []
        with ZipFile(zf, "x") as archive:
            for i in fixed:
                t = traces.supplied(book, src[i])
                page = library.photograph(proc, t)
                for j in range(4):
                    row = cache.turns[i * 4 + j]
                    request = cache.prompt(row)
                    job = (request.planes[1], page, t)
                    events = []
                    (out,), lost = p.generate(
                        net,
                        proc,
                        writer,
                        [job],
                        before_feedback=lambda i, t, a: events.append(a),
                    )
                    assert tuple(events) == out.path
                    r = steps(net, writer, proc, job, out)
                    examples.append(traces.archive(archive, seen, out))
                    reports.append(
                        dict(index=i, j=j, stop=out.stop, rank_loss=lost[0], **r)
                    )
        reopened = set()
        with ZipFile(zf) as archive:
            for i, rec in enumerate(examples):
                t = traces.supplied(book, src[fixed[i // 4]])
                traces.replay(archive, reopened, rec, t)
        assert seen == reopened
    s.publish(
        name,
        start,
        bound,
        fit=pin,
        mode=mode,
        teacher=inspected,
        checks=reports,
        gpu=gpu,
        records=c.rows(s.W / f"fit-{mode}.jsonl.gz", examples),
        packets=c.sha(zf),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
