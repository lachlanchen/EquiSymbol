"""Two label-blind interventions sharing sources and frozen language weights."""

from __future__ import annotations
import sys
import time

import numpy as np
import torch

from radial.stream_match_router import mix, MODES, Router, Routed
from radial.stream_match_aligned import prompt
from radial.stream_atlas import luminance, normalize
from radial.stream_brush import tile
from radial.stream_interleaved import Occurrences
from radial.stream_visual_match import OLD, NEW, InkStem
from research import emit_stream_visual_match as prior
from research.emit_stream_visual_match import (
    NEW_SET,
    OLD_SET,
    model,
    previous,
    regression,
    read,
    write,
    sha,
    load_rows,
    save_rows,
)
from research.train_stream_match_router import PUB, LOCAL, attest, MODEL, gpu, resources

EARLIER = "6615044cb852cc69c323acb3c3edffac83a44cfa1ff264e1ceb3d20c9ca7a93c"
FREEZE = PUB / "freeze.json"
REQUESTS = prior.REQUESTS
GROUPS = (NEW_SET, OLD_SET)
RULES = prior.RULES + MODES


def file(group, method):
    if method in prior.RULES:
        return prior.file(group, method)
    if group not in GROUPS or method not in MODES:
        raise ValueError("Unknown experiment")
    return LOCAL / f"{group}.{method}.jsonl.gz"


def identities(pin):
    gate, old = attest(pin)
    previous, h, doc = prior.frozen(EARLIER)
    if previous["bindings"]["fit"] != gate["bindings"]["previous"]:
        raise ValueError("Mismatch in earlier training state")
    inputs = dict(
        previous=EARLIER, fit=pin, code=sha(__file__), layout=sha("radial/stream_match_aligned.py")
    )
    return inputs, previous, h, doc, gate, old


def frozen(pin):
    if not __debug__ or not pin or sha(FREEZE) != pin:
        raise ValueError("Both answer archives required")
    r = read(FREEZE)
    bindings, early, h, doc, _, _ = identities(r["bindings"]["fit"])
    assert r["bindings"] == bindings and r["requests"] == early["requests"]
    assert set(r["outputs"]) == set(GROUPS)
    for name in GROUPS:
        assert tuple(r["outputs"][name]) == RULES
        for method in RULES:
            z = r["outputs"][name][method]
            if method in MODES:
                assert sha(file(name, method)) == z["sha256"]
                assert z["requests"] == (doc["cases"] if name == NEW_SET else 800)
                assert not z["mode_changes"] and z["cue_error"] <= 2e-6
            else:
                assert z == early["outputs"][name][method]
    return r, h, doc


@torch.inference_mode()
def cameras(glyphs, base, writing, device):
    planes = []
    for g in glyphs:
        old = normalize(luminance(g))
        new = tile(g.original())
        planes.append(np.stack((old, np.zeros_like(old) if new is None else new)))
    views = prior.bank(base, writing, torch.from_numpy(np.stack(planes)), device)
    assert torch.isfinite(views).all()
    return views[:, :OLD].contiguous(), views[:, OLD:].contiguous()


def taps(memory, prob):
    m = memory.index.size(1)
    old = prob[:, :, :-1]
    shifted = torch.nn.functional.pad(old, (2, 2)).unfold(-1, m, 1)
    previous = memory.index[:, None, :] < memory.index[:, :, None]
    allowed = memory.present[:, None, :] & previous
    return (shifted * allowed[:, :, None, :]).reshape(len(old), m * 5, m)


@torch.inference_mode()
def diagnostics(memory, check=True):
    """Read the last visible cue before decoding, never a generated action."""
    p, r, w = memory.components()
    probs = mix(p, r, w)
    err = w.new_zeros(())
    if check:
        for observed, ref in [(memory.features, p), (memory.coordinates[:, :, :NEW], r)]:
            oracle = Occurrences(memory.index, memory.present, memory.objects, observed)
            err = torch.maximum(err, (oracle.cues() - taps(memory, ref)).abs().amax())
    last = memory.index.masked_fill(~memory.present, -1).argmax(1)
    b = torch.arange(len(p), device=p.device)

    def winner(view):
        # Return -1 for null, independent of batch padding.
        win = view[b, last].argmax(1)
        return win.masked_fill(win == view.size(2) - 1, -1)

    ap, ar, am = [winner(x) for x in (p, r, probs)]
    summary = torch.stack(
        (
            w[b, last],
            p[b, last, -1],
            r[b, last, -1],
            probs[b, last, -1],
            ap,
            ar,
            am,
            memory.present.sum(-1),
            memory.index[b, last],
        ),
        -1,
    )
    return summary, err


def diagnostic(row):
    a, u, v, m, p, r, z, size, index = row
    assert 1 <= size and 0 < index and all(-1 <= j < size - 1 for j in (p, r, z))
    assert all(0 <= x <= 1.000001 for x in (a, u, v, m))
    return dict(
        brush=a, null=[u, v, m], preferred=list(map(int, [p, r, z])), images=int(size), time=int(index)
    )


@torch.inference_mode()
def answers(system, adapter, records, mode, views, gate):
    check = model.FieldComparison(adapter)
    writer = model.Decoder(system.net, check)
    feedback = model.Feedback()
    rows = [None] * len(records)
    errors = []
    strided = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step, ids in enumerate(model.batches(records), 1):
        prompt_batch = prompt([records[i] for i in ids], writer.device, *views, gate)
        summary, delta = diagnostics(prompt_batch.occurrences)
        errors.append(delta)
        orig = Routed.components(prompt_batch.occurrences)
        aligned = prompt_batch.occurrences.components()
        strided.append(torch.stack([(x - y).abs().amax() for x, y in zip(orig, aligned, strict=True)]))
        out = writer.generate(prompt_batch, model.LIMIT, field=True, wire=feedback)
        for i, ids_out, meta, attn in zip(ids, out, check.pop(out), summary.tolist(), strict=True):
            rows[i] = dict(
                id=i,
                actions=list(ids_out),
                stop=model.reference_stop(ids_out),
                basis=meta,
                attention=diagnostic(attn),
            )
        if step % 100 == 0:
            print(mode, step, round(time.perf_counter() - start, 2), flush=True)
    torch.cuda.synchronize()
    assert feedback.count == sum(len(r["actions"]) for r in rows)
    worst = float(torch.stack(errors).amax())
    drift = torch.stack(strided).amax(0).tolist()
    print("max deviation of strided and separate", drift, "new vs reference", worst, flush=True)
    assert worst <= 2e-6
    return rows, dict(
        requests=len(records),
        decisions=feedback.count,
        cue_error=worst,
        stride_differences=drift,
        seconds=time.perf_counter() - start,
        batches=step,
        mode_changes=sum(r["basis"]["mode_changes"] for r in rows),
        slot_error=max(r["basis"]["slot_error"] for r in rows),
    )


def main(pin):
    start = time.perf_counter()
    assert (
        __debug__ and not FREEZE.exists() and not any(file(s, m).exists() for s in GROUPS for m in MODES)
    )
    model.cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with gpu() as (run, root):
        bindings, original, h, doc, gate, old = identities(pin)
        device = run.device
        system = model.restore("chosen", h["language"], device)
        adapter = model.load_fit(
            "visual", h["adapter"], h["language"], prior.past.first.STROKE, system.net.cfg, device
        )
        camera = prior.past.first.encoder({}, "original", device)
        ink = InkStem.load(prior.STEM, old["stem"]["digest"], device)
        net = Router.load(MODEL, gate["state"], device)
        modules = dict(language=system.net, adapter=adapter, original=camera, brush=ink, router=net)
        inventory = {k: prior.count(m) for k, m in modules.items()}
        outputs = {}
        preparation = {}
        _, joint = previous.language()
        for group in GROUPS:
            now = time.perf_counter()
            if group == NEW_SET:
                glyphs, items = prior.assemble(doc, joint)
                assert items == list(load_rows(REQUESTS, original["requests"]))
            else:
                glyphs, items = regression(h)
            records = model.prepare(items, "visual")
            assert all(not r.target for r in records)
            views = cameras(glyphs, camera, ink, device)
            torch.cuda.synchronize()
            preparation[group] = dict(images=len(glyphs), seconds=time.perf_counter() - now)
            outputs[group] = original["outputs"][group].copy()
            print("prepared", group, preparation[group], flush=True)
            for k in MODES:
                data, stats = answers(system, adapter, records, k, views, net if k == "router" else None)
                assert not stats["mode_changes"]
                outputs[group][k] = dict(sha256=save_rows(file(group, k), data), **stats)
                print(group, k, stats, flush=True)
            del glyphs, views, data, records, items
        assert identities(pin)[0] == bindings and time.perf_counter() - start < 5400
        write(
            FREEZE,
            dict(
                bindings=bindings,
                requests=original["requests"],
                inventory=inventory,
                outputs=outputs,
                preparation=preparation,
                resources=resources(run, root, start),
            ),
        )
        frozen(sha(FREEZE))
        print(sha(FREEZE), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
