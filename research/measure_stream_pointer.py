"""Measure last-query attention, without fitting or producing any reply."""

from __future__ import annotations

from contextlib import ExitStack
from hashlib import sha256
from collections import Counter
from time import perf_counter
import sys
from importlib.metadata import version

import torch
import numpy as np
from radial import stream_pointer_attention as trace
from radial.stream_selection_base import lexicon, frozen, PIN, CARD
from radial.stream_partner import Partner
from radial.stream_visual_slots import PIN as RELEASE, REV, ASSETS

from research import observe_stream_pointer as lens
from research.stream_legend import sha, read, write

HERE = "research/measure_stream_pointer.py"
ARMS = ("native", "partner")
PINS = [
    HERE,
    "radial/stream_pointer_attention.py",
    "radial/stream_selection_base.py",
    "radial/stream_actions.py",
    "radial/stream_codec.py",
    "radial/stream_language.py",
    "radial/stream_partner.py",
    "radial/stream_visual_slots.py",
    str(CARD),
]


def files(key):
    if key not in ARMS:
        raise ValueError("Choose a trained language source")
    return lens.data.HERE / (key + ".u8"), lens.data.OUT / (key + "-heads.json")


def bindings():
    from transformers.models.qwen3_vl import modeling_qwen3_vl as implementation

    assert sha(CARD) == PIN and sha(ASSETS) == RELEASE
    return {k: sha(k) for k in PINS} | dict(partner=RELEASE, hf=sha(implementation.__file__))


def checked(key, record, source):
    path, report = files(key)
    if not record or sha(report) != record:
        raise ValueError("Unrecognized feature bank")
    s = read(report)
    assert s["arm"] == key and s["bindings"] == bindings() and s["observation"] == source
    assert sha(path) == s["measurements"] and path.stat().st_size == s["positions"] * trace.WIDTHS[key]
    return s


def restore(method, device):
    codec, joint = lexicon()
    if method == "native":
        model, info = frozen(device)
        return joint.alphabet, model, info
    if method != "partner":
        raise ValueError("Missing language model")
    partner = Partner.load(joint.alphabet.spelling.tiles, device=device)
    net = partner.net.model.language_model
    details = dict(
        revision=REV,
        parameters=partner.model_parameters,
        language=sum(q.numel() for q in net.parameters()),
        visual=partner.visual_parameters,
    )
    return partner.channel.alphabet, net, details


def readings(rows, reading, alphabet):
    keys = []
    for spec in rows:
        a, q, p = map(int, (spec["keys"], spec["question"], spec["page"]))
        received = lens.sight.spell(alphabet, reading[a : a + q + p])
        keys.append((received[:q], received[q:]))
    return keys


def probe(method, net, alphabet, text):
    # The first real response point with no padding. Recombine the captured
    # weights with the *actual* values, compare against the value sum fed
    # into every output projection of the unchanged language model.
    question, page = text
    v = trace.partition(method, alphabet, question, page)[0]
    device = next(net.parameters()).device
    length = len(v.ids)
    ids = torch.tensor([v.ids], device=device)
    last = torch.tensor([length - 1], device=device)
    values = []
    actual = []

    def add(module, args, value):
        if method == "native":
            obj = net.layers[net.route[len(values)]]
            z = value.view(1, length, -1, obj.dim)[:, :, -obj.kv :]
        else:
            obj = net.layers[len(values)].self_attn
            z = value.view(1, length, -1, obj.head_dim)
        values.append(z[0].float())

    def compare(module, args):
        actual.append(args[0][0, -1].clone().float())

    with ExitStack() as stack:
        for layer in net.layers:
            if method == "native":
                vp, proj = layer.qkv, layer.output
            else:
                vp, proj = layer.self_attn.v_proj, layer.self_attn.o_proj
            stack.callback(vp.register_forward_hook(add).remove)
            stack.callback(proj.register_forward_pre_hook(compare).remove)
        fn = trace.native_rows if method == "native" else trace.partner_rows
        weights = fn(net, ids, last)
    assert len(actual) == len(values) == len(net.layers)
    block = weights.shape[-1] // len(values)
    expected = []
    for j, z in enumerate(values):
        factor = weights[0, :, j * block : (j + 1) * block]
        expanded = z.repeat_interleave(block // z.shape[1], 1)
        expected.append((expanded * factor[..., None]).sum(0).flatten())
    ab = torch.cat(expected)
    obs = torch.cat(actual)
    delta = (ab - obs).abs()
    rel = (delta.norm() / obs.norm().clamp_min(1e-8)).item()
    if not rel < 0.025:
        raise ArithmeticError(("Unexplained reconstruction residual", rel))
    return dict(
        tokens=length,
        layers=len(values),
        heads=weights.shape[-1],
        relative_l2=rel,
        max_absolute=delta.max().item(),
        outputs=ab.numel(),
    )


@torch.inference_mode()
def main(method, source):
    t = perf_counter()
    lens.numerical()
    torch.set_num_threads(1)
    path, out = files(method)
    if out.exists() or path.exists():
        raise ValueError("Preserve original heads")
    s = lens.validate(source)
    bind = bindings()
    card = dict(
        arm=method,
        bindings=bind,
        observation=source,
        material=s["material"],
        versions={k: version(k) for k in ("torch", "transformers", "tokenizers", "numpy")},
    )
    _, obs, names = lens.load()
    idx, _ = lens.data.rows()
    prompts = sha256()
    count = Counter()
    high = 0
    pos = 0
    with lens.job(0.8) as run:
        start = lens.energy(run.gpus)
        alphabet, net, info = restore(method, run.device)
        first = [readings(idx[np.flatnonzero(idx["task"] == i)[:1]], obs, names)[0] for i in (0, 1)]
        diagnostics = [probe(method, net, alphabet, r) for r in first]
        print("values", diagnostics, flush=True)

        def record(i, parts):
            nonlocal high
            count["queries"] += 1
            count["partitioned"] += int(len(parts) > 1)
            prompts.update(len(parts).to_bytes(4, "big"))
            for v in parts:
                count["views"] += 1
                count["tokens"] += len(v.ids)
                high = max(high, len(v.ids))
                prompts.update(np.asarray([v.left, v.right, len(v.ids), *v.ids], dtype="<u4").tobytes())

        t0 = perf_counter()
        with path.open("xb") as fp:
            for start_row in range(0, len(idx), 512):
                batch = idx[start_row : start_row + 512]
                pairs = readings(batch, obs, names)
                assert pos == int(batch[0]["keys"])
                hidden = trace.evidence(
                    method, alphabet, net, pairs, verify=start_row == 0, notify=record
                )
                result = torch.cat(hidden).cpu().numpy()
                assert result.shape == (sum(len(a) + len(b) for a, b in pairs), trace.WIDTHS[method])
                fp.write(result.tobytes())
                pos += len(result)
                if not start_row % 2048:
                    print(
                        start_row + len(batch),
                        pos,
                        count["tokens"],
                        count["partitioned"],
                        round(perf_counter() - t0, 2),
                        flush=True,
                    )
        torch.cuda.synchronize()
        assert count["queries"] == len(idx) and pos == len(obs) and count["views"] >= len(idx)
        card.update(
            counts=dict(count),
            longest=high,
            positions=pos,
            prompts=prompts.hexdigest(),
            model=info,
            checks=diagnostics,
            seconds=perf_counter() - t0,
            energy_before=start,
            energy_after=lens.energy(run.gpus),
            measurements=sha(path),
            cost=lens.limits(t, run),
        )
    write(out, card)
    print(sha(out), card["counts"], card["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
