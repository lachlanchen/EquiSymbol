"""Check a complete pass and exact signal layout before deriving any parameters."""

from contextlib import contextmanager
from io import BytesIO
import sys
from zipfile import ZipFile

import numpy as np
import torch
from safetensors.torch import save

from . import audit, material, observations as obs, train, emit, study as d
from .study import c, model as f


@contextmanager
def dense(net, target):
    """Independently repeat the full attention product at the outside and middle blocks."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        apply_rotary_pos_emb,
        repeat_kv,
    )

    first = target.ids.index(f.prompt.IMAGE_ID)
    end = first + target.planes[0].length
    layers = net.model.language_model.layers
    handles = []
    values = {}

    def measure(mod, args, kw):
        x = kw["hidden_states"] if "hidden_states" in kw else args[0]

        def norm(a, normal):
            return normal(a(x).reshape(1, x.shape[1], -1, mod.head_dim)).transpose(1, 2)

        q, k = apply_rotary_pos_emb(
            norm(mod.q_proj, mod.q_norm),
            norm(mod.k_proj, mod.k_norm),
            *kw["position_embeddings"],
        )
        k = repeat_kv(k, mod.num_key_value_groups)
        all_scores = (q.float() @ k.float().transpose(-1, -2)) * mod.scaling
        values[mod.layer_idx] = (
            all_scores[0, :, [end, -1], first:end].permute(1, 2, 0).contiguous()
        )

    try:
        for i in (0, len(layers) // 2, len(layers) - 1):
            handles.append(
                layers[i].self_attn.register_forward_pre_hook(measure, with_kwargs=True)
            )
        yield values
    finally:
        for handle in handles:
            handle.remove()


def check_one(net, proc, scale, item, page, table):
    req, hw = obs.prompt(proc, page, item["question"])
    num = f.HEADS[scale][1]
    with torch.inference_mode(), dense(net, req) as reference:
        step = f.session.input_step(net.model, req)
        with f.observe(net, req) as tape:
            probed = net.model(**step, use_cache=True)
        error = max((raw - tape[i]).abs().max().item() for i, raw in reference.items())
        assert len(reference) == 3 and error < 0.001
        raw, _ = f.project(tape)
        assert raw.shape == (2, hw[0] * hw[1], num * len(tape))
        observed = probed.last_hidden_state[:, -1].clone()
        del probed
        alone = f.prefill(net, req, watch=False)
        assert torch.equal(observed, alone.last)
        logits = net.lm_head(alone.last)[0]
        del alone
        e = obs.target(hw, item["boxes"], item["size"])
        edges = torch.from_numpy(train.topology(hw, e.size)).to(net.device)
        valid = torch.ones((1, e.size), device=net.device, dtype=torch.bool)
        # An independent spatial forward calculation with fixed, nonzero diagnostic weights.
        max_delta = 0.0
        for arm, w in table.items():
            pixels = f.direct(raw, w, arm)
            prediction = train.padded(pixels[None], valid, edges[None])
            policy = f.field(raw, hw, w, arm)
            np.testing.assert_allclose(
                prediction.double().softmax(1).cpu().numpy().reshape(hw),
                policy,
                rtol=0.0001,
                atol=1e-7,
            )
            expected = -(e * np.log(policy)).sum()
            got = train.loss(
                prediction, valid, torch.tensor(e.ravel(), device=net.device)[None]
            ).item()
            max_delta = max(max_delta, abs(got - expected))
        assert max_delta < 1e-4
    item = dict(item, index=0, rgb=fingerprint(page))
    archive = BytesIO()
    traces = BytesIO()
    used = set()
    with ZipFile(archive, "w") as z:
        result = emit.record(net, proc, scale, table, item, page, z, used, traces)
    result = c.orjson.loads(c.orjson.dumps(result))
    q = result["arms"]["overview"]["output"]["record"]
    word = q["feedback"][0]
    assert (
        logits[word]
        == torch.cat((logits[: f.surface.CONTENT], logits[list(f.surface.STOPS)])).max()
    )
    traces.seek(0)
    reopened = set()
    with ZipFile(archive) as z:
        crops, drift = audit.inspect(
            proc,
            scale,
            {k: v.cpu() for k, v in table.items()},
            item,
            page,
            result,
            z,
            reopened,
            traces,
        )
    assert reopened == used and not traces.read(1)
    return dict(
        image=item["encoded"],
        key=item["id"],
        hw=hw,
        probe_blocks=list(reference),
        max_dot_error=error,
        unchanged=True,
        loss_drift=max_delta,
        crop_probability_drift=drift,
        crops=crops,
        decisions={
            k: len(v["output"]["record"]["feedback"]) for k, v in result["arms"].items()
        },
        packet_hashes=sorted(used),
        first_action_maximal=True,
    )


def fingerprint(page):
    return emit.ink.visual_hash(page)


def preview(scale, pin, method):
    name = d.label(scale, "preview")
    t = d.begin(name, cuda=True)
    d.original(pin)
    c.check(d.E / "equation.md", method)
    pins = d.bind()
    meta = {}
    samples = []
    with d.restore(scale, meta) as (net, proc):
        rnd = torch.Generator().manual_seed(1200410)
        table = {
            m: torch.randn(
                (f.variables(m), int(np.prod(f.HEADS[scale]))), generator=rnd
            )
            .mul_(0.001)
            .to(net.device)
            for m in f.WEIGHTS
            if m in f.ORDER[scale]
        }
        before = c.digest(save({k: v.cpu() for k, v in table.items()}))
        for item, raw in material.originals(pin, "train"):
            page = material.picture(raw)
            samples.append(check_one(net, proc, scale, item, page, table))
            print("checked", len(samples), samples[-1]["max_dot_error"], flush=True)
            if len(samples) == 3:
                break
        assert len(samples) == 3 and before == c.digest(
            save({k: v.cpu() for k, v in table.items()})
        )
    d.publish(
        name,
        dict(
            data=pin,
            method=method,
            state=meta,
            cases=samples,
            implementation=pins,
            diagnostic=before,
            updates=0,
        ),
        t,
        pins,
    )


if __name__ == "__main__":
    preview(*sys.argv[1:])
