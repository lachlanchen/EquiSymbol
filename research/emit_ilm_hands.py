"""Match every anonymous handwritten image to an interchangeable pictured alphabet."""

from __future__ import annotations

from functools import partial
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from radial.ilm.mark_encoder import load_encoder
from research import prepare_ilm_hands as data, measure_ilm_hands as kernel
from research import emit_ilm_impressions as prior, train_ilm_impressions as training
from research.stream_legend import sha, write

ARMS = ("raw", "detached", "predict", "moved", "qwen")
SEED = 604223
BATCH = kernel.BATCH
VISION = "qwen"
PARAMS = 406957056
PROGRAMS = [
    Path(__file__),
    Path(kernel.__file__),
    Path(prior.__file__),
    Path("research/stream_writing_teacher.py"),
    Path("radial/stream_visual_slots.py"),
    Path(data.__file__),
]
HOME = data.HOME / "blind"
PUBLIC = data.PUB / "runs"
SINGLE = "one"
BOTH = ("one", "many")
FROZEN = data.PUB / "freeze.json"


def point(arm):
    if arm not in ARMS:
        raise ValueError("Protocol condition required")
    return PUBLIC / (arm + ".json")


def bindings(source, model):
    s = data.authenticate(source)
    h = prior.authenticate(model)
    assert h["binding"]["preparation"] == s["bindings"]["print_source"]
    assert h["binding"]["verification"] == s["bindings"]["print_check"]
    return dict(
        source=source,
        print_ledger=model,
        programs={str(p.resolve().relative_to(Path.cwd())): sha(p) for p in PROGRAMS},
        weights={
            arm: h["binding"]["fits"][training.tag(arm, SEED)]["weights"] for arm in training.learn.ARMS
        },
    )


def extract(arm, b, device):
    if arm == "raw":
        return kernel.raw, dict(parameters=0), None
    if arm == VISION:
        from radial.stream_visual_slots import VisualSlots, REV, PIN
        from research.stream_writing_teacher import Vision
        from transformers.models.qwen3_vl import modeling_qwen3_vl as revision

        slots = VisualSlots.load(device=device, dtype=torch.bfloat16)
        optic = Vision(slots.visual)
        count = training.size(slots.visual)
        assert count == PARAMS
        info = dict(
            parameters=count,
            visual_revision=REV,
            sources=PIN,
            runtime=sha(revision.__file__),
            weight_bytes=sum(v.numel() * v.element_size() for v in slots.visual.parameters()),
        )
        return partial(kernel.qwen_layer, optic), info, partial(kernel.validate_qwen, slots, optic)
    file = training.MODELS / (training.tag(arm, SEED) + ".safetensors")
    model = load_encoder(file, b["weights"][arm], device=device)
    return (
        partial(native, model),
        dict(
            parameters=training.size(model),
            weight_bytes=sum(v.numel() * v.element_size() for v in model.parameters()),
            file_bytes=file.stat().st_size,
            sha256=b["weights"][arm],
        ),
        None,
    )


def native(net, x):
    return net(x.float() / 255.0)


def encode(encoder, raw, *, uniform_tail=False):
    # Assign whole feature blocks without momentarily doubling the archival key set.
    result = None
    for j, batch in enumerate(raw.split(BATCH)):
        # Keep the optical transformer's GEMM shapes fixed across archival
        # banks. Attention is per image. Trim before storing any feature.
        if uniform_tail and len(batch) < BATCH:
            extra = batch.new_zeros((BATCH - len(batch), *batch.shape[1:]))
            view = encoder(torch.cat((batch, extra)))[: len(batch)]
        else:
            view = encoder(batch)
        if result is None:
            result = torch.empty((len(raw), view.shape[1]), dtype=torch.float32, device=view.device)
        result[j * BATCH : j * BATCH + len(batch)].copy_(view)
    return result


def archive(root, name, x):
    a = x.detach().cpu().numpy() if torch.is_tensor(x) else x
    np.save(root / (name + ".npy"), a, allow_pickle=False)


def rank(query, keys):
    vote = []
    scores = []
    for segment in query.split(BATCH):
        labels, values = kernel.top_five(segment, keys)
        vote.append(labels.to(torch.int32))
        scores.append(values)
    return torch.cat(vote), torch.cat(scores)


@torch.inference_mode()
def process(arm, b, root, device):
    t = perf_counter()
    obs, ordinal, book, widths = data.visual(b["source"])
    q = torch.from_numpy(obs).to(device)
    k = torch.from_numpy(book).to(device)
    del obs, book
    base = kernel.measure(t)
    t = perf_counter()
    feature, hardware, verify = extract(arm, b, device)
    load = kernel.measure(t)
    checks = verify(k[:32]) if verify is not None else {}
    print(arm, hardware["parameters"], "validation", checks, flush=True)
    subscript = torch.tensor(np.r_[0, np.cumsum(widths[:-1], dtype=np.int64)], device=device)
    firsts = k[subscript]
    torch.cuda.synchronize()
    # Build a genuinely independent One gallery. A single reference is not
    # charged the cost of encoding all the additional examples.
    t = perf_counter()
    ref = encode(feature, firsts, uniform_tail=arm == VISION)
    center = ref.mean(0, keepdim=True) if arm == VISION else None
    one = kernel.panel(ref, center)
    one_time = kernel.measure(t)
    kernel.verify(one, data.N)
    timing, fast = kernel.serve(feature, q, one, center)
    print("warm", arm, timing["batch"]["median"], timing["single"]["median"], flush=True)
    t = perf_counter()
    full = encode(feature, k, uniform_tail=arm == VISION)
    reencoded, many, shift = kernel.make_gallery(full, widths, center=arm == VISION)
    multiple_time = kernel.measure(t)
    kernel.verify(many, data.N)
    diff = float((one - reencoded).abs().max())
    assert diff < 0.005
    if arm == VISION:
        assert diff == 0 and torch.equal(center, shift)
        archive(root, "shift", center)
    del full, reencoded
    torch.cuda.synchronize()
    t = perf_counter()
    coded = encode(feature, q, uniform_tail=arm == VISION)
    held = kernel.panel(coded, center)
    query_time = kernel.measure(t)
    kernel.verify(held, len(q))
    archive(root, "active", ordinal)
    archive(root, "queries", held)
    banks = {"one": (held, one), "many": (held, many)}
    if arm == VISION:
        banks["uncentered"] = (kernel.panel(coded), kernel.panel(ref))
        archive(root, "queries_unshifted", banks["uncentered"][0])
    timings = {}
    for name, (inputs, keys) in banks.items():
        torch.cuda.synchronize()
        t = perf_counter()
        winner, values = rank(inputs, keys)
        elapsed = kernel.measure(t)
        assert winner.shape == values.shape == (len(q), 5) and torch.isfinite(values).all()
        assert (values[:, 1:] <= values[:, :-1]).all()
        archive(root, name, keys)
        archive(root, name + "_positions", winner)
        archive(root, name + "_scores", values)
        timings[name] = dict(
            seconds=elapsed, ties=int((values[:, 0] == values[:, 1]).sum()), scores=len(q) * len(keys)
        )
        if name == SINGLE:
            for key, positions in fast.items():
                agreement = winner[: len(positions), 0].cpu().numpy() == positions
                timing[key]["agreement"] = int(agreement.sum())
                archive(root, "warm_" + key, positions)
            assert timing["batch"]["agreement"] == kernel.SAMPLES
    return dict(
        encoder=hardware,
        checks=checks,
        n=len(q),
        empty=data.TOTAL - len(q),
        k=len(one),
        dim=one.shape[1],
        key_bytes=one.numel() * 4,
        query_bytes=one.shape[1] * 4,
        reference_drift=diff,
        reading_seconds=base,
        restore_seconds=load,
        one_seconds=one_time,
        many_seconds=multiple_time,
        query_seconds=query_time,
        ranking=timings,
        benchmark=timing,
    )


def main(source, model, arm):
    t = perf_counter()
    report = point(arm)
    path = HOME / arm
    if report.exists() or path.exists() or FROZEN.exists():
        raise FileExistsError(arm)
    training.check_limit()
    b = bindings(source, model)
    HOME.mkdir(parents=True, exist_ok=True)
    with training.job(0.72) as gpu, TemporaryDirectory(dir=HOME) as directory:
        training.only_gpu(gpu)
        first = training.energy(gpu.gpus)
        root = Path(directory) / "run"
        root.mkdir()
        r = process(arm, b, root, gpu.device)
        end = training.energy(gpu.gpus)
        files = {p.name: sha(p) for p in sorted(root.iterdir())}
        assert bindings(source, model) == b
        cost = training.resources(t)
        assert cost["allocated"] < 18 * 2**30 and cost["wall_seconds"] < 5400 and not cost["swap"]
        root.rename(path)
        write(report, dict(bindings=b, arm=arm, **r, files=files, cost=cost, energy_mJ=[first, end]))
        print(sha(report), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
