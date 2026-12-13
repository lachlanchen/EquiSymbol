"""Continue the interleaved image adapter on original Hán-Nôm pages only."""

from __future__ import annotations
import math
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from radial.stream_neighbor import PageReader, pack, ACTIONS
from radial.stream_match_router import Router
from radial.stream_visual_match import InkStem
from radial.stream_local_words import lexicon, Bound
from radial.stream_mix_decode import Decoder
from research import prepare_stream_neighbor_training as corpus
from research import train_stream_match_router as route
from research import emit_stream_interleaved as origin
from research.stream_legend import read, write, sha
from research.stream_writing_draws import gpu, resources

PUB, ROOT = corpus.PUB, corpus.ROOT
CONTROL = "4b4529032531791172ba0748612b5500126a74c205b65e6167116518236a3294"
CFG = "ae546d28e9f58ba1debf36e28667d1edd2305beb2cdec7b3d516896fd65724d2"
ARMS = ("frozen", "continue", "displace")
UNITS = (
    *corpus.FILES,
    "research/train_stream_neighbor.py",
    "research/emit_stream_interleaved.py",
    "research/train_stream_interleaved.py",
    "radial/stream_interleaved.py",
    "radial/stream_mix_decode.py",
    "research/stream_writing_draws.py",
    "research/train_stream_match_router.py",
    "research/stream_exam_kit.py",
)
UPDATES = corpus.UPDATES
TRIPLES = corpus.BATCH


def output(name):
    if name not in ARMS[1:]:
        raise ValueError(name)
    return PUB / (name + ".json")


def state(name):
    output(name)
    return ROOT / (name + ".safetensors")


def attest(name, pin):
    if not __debug__ or not pin or sha(output(name)) != pin:
        raise ValueError("Unknown fit")
    z = read(output(name))
    assert z["code"] == {a: sha(a) for a in UNITS}
    assert z["arm"] == name and z["control"] == CONTROL and z["backbone"] == CFG
    assert z["updates"] == UPDATES and z["weights"] == sha(state(name)) and z["seed"] == corpus.SEED
    assert z["data"] == sha(corpus.READY) and z["router"] == sha(route.FIT)
    return z


def fixed(router, device):
    config, early = route.attest(router)
    system = origin.restore("chosen", CFG, device)
    old = origin.load_fit("visual", CONTROL, CFG, route.before.first.STROKE, system.net.cfg, device)
    encoder = route.before.first.encoder({}, "original", device)
    pen = InkStem.load(route.before.STEM, early["stem"]["digest"], device)
    gate = Router.load(route.MODEL, config["state"], device)
    assert not any(
        p.requires_grad for module in (system.net, old, encoder, pen, gate) for p in module.parameters()
    )
    assert not system.net.training
    return system, old, encoder, pen, gate


def setup(kind, net, initial):
    if kind not in ARMS:
        raise ValueError("Unknown arm")
    obj = PageReader(net.cfg, kind == "displace")
    partial = obj.load_state_dict(initial.state_dict(), strict=False)
    wanted = (
        {"displacement.anchor.weight", "displacement.mix.weight", "displacement.mix.bias"}
        if kind == "displace"
        else set()
    )
    assert set(partial.missing_keys) == wanted and not partial.unexpected_keys
    assert obj.learned == initial.learned + (net.cfg.width * (96 + 6) + 6 if wanted else 0)
    return obj.to(next(net.parameters()).device)


def restored(name, pin, net, old):
    model = setup(name, net, old)
    if name != "frozen":
        z = attest(name, pin)
        model.load_state_dict(load_file(state(name)), strict=True)
        assert z["parameters"] == model.learned
    else:
        assert pin == CONTROL
    return model.eval().requires_grad_(False)


def schedule(step):
    if not 1 <= step <= UPDATES:
        raise ValueError("Invalid step")
    return 0.0003 * (
        step / 192 if step <= 192 else 0.525 + 0.475 * math.cos(math.pi * (step - 192) / (UPDATES - 192))
    )


def pieces(batch):
    size = min(len(batch), 8192 // max(b.length for b in batch))
    assert size >= 1
    for j in range(0, len(batch), size):
        yield batch[j : j + size]


def losses(net, table, views, gate, model, batch):
    section = pack(batch, views, gate, teach=True)
    state = model.states(net, table, section.tokens, section.occurrences)
    locations = section.lengths[:, None] + table.new_tensor([-1, 0], dtype=torch.long)
    owner = torch.arange(len(batch), device=state.device).repeat_interleave(2)
    targets = torch.tensor([r.target for r in batch], dtype=torch.long, device=state.device).flatten()
    keys = model.keys(state, section.occurrences)
    scores = model.score(table, state[owner, locations.flatten()], keys, owner)
    return scores.loss(targets).reshape(len(batch), 2), section.tokens.numel()


def train(net, model, gate, views, spec, order, lookup):
    t = time.perf_counter()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01, fused=True)
    table = net.dic().detach()
    assert not table.requires_grad
    evidence = []
    n = padded = observed = 0
    total = views.new_zeros(3)
    model.train()
    for k, group in enumerate(order, 1):
        batch = [b for x in group for b in corpus.bind(spec, x, lookup, targets=True)]
        assert len(batch) == 3 * TRIPLES
        observed += sum(b.length for b in batch)
        opt.param_groups[0]["lr"] = schedule(k)
        opt.zero_grad(set_to_none=True)
        for sub in pieces(batch):
            with torch.autocast(table.device.type, dtype=torch.bfloat16):
                value, num = losses(net, table, views, gate, model, sub)
                cost = value.sum() / (2 * len(batch))
            assert num <= 8192
            padded += num
            n += 1
            cost.backward()
            total[:2] += value.detach().sum(0) / len(batch)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        total[-1] += norm
        if k % 128 == 0:
            a, b, c = (total / 128).tolist()
            assert math.isfinite(a + b + c) and torch.cuda.max_memory_allocated() <= 18 * 2**30
            stamp = time.perf_counter() - t
            evidence.append(
                dict(
                    step=k,
                    picture=a,
                    ending=b,
                    norm=c,
                    seconds=stamp,
                    rate=schedule(k),
                    peak=torch.cuda.max_memory_allocated(),
                )
            )
            print(k, round(a, 4), round(b, 4), round(c, 4), round(stamp, 2), padded, flush=True)
            total.zero_()
    assert k == UPDATES and all(torch.isfinite(p).all() for p in model.parameters())
    assert observed == read(corpus.READY)["positions"]
    return dict(
        updates=k,
        seconds=time.perf_counter() - t,
        micros=n,
        padded=padded,
        positions=observed,
        questions=TRIPLES * 3 * k,
        targets=TRIPLES * 6 * k,
        curve=evidence,
    )


@torch.inference_mode()
def validation(net, adapter, gate, views, spec, lookup):
    # The target action is inspected only after greedy decoding. Each question
    # has the development drawing as its last image, in addition to its page.
    start = time.perf_counter()
    samples = [b for triple in spec["dev"] for b in corpus.bind(spec, triple, lookup, targets=True)]
    check = origin.FieldComparison(adapter)
    decoder = Decoder(net, check)
    wire = origin.Feedback()
    correct = []
    changed = 0
    maximum = 0
    for i in range(0, len(samples), 24):
        rows = samples[i : i + 24]
        q = [Bound(b.prompt, (), b.objects) for b in rows]
        tokens = pack(q, views, gate)
        out = decoder.generate(tokens, ACTIONS, wire=wire)
        diag = check.pop(out)
        correct.extend(a == b.target for a, b in zip(out, rows, strict=True))
        maximum = max(maximum, max(r["slot_error"] for r in diag))
        changed += sum(r["mode_changes"] for r in diag)
    hits = np.asarray(correct).reshape(-1, 3)
    assert hits.shape == (200, 3)
    return dict(
        questions=len(correct),
        correct=hits.sum(0).tolist(),
        both=int(hits[:, ::2].all(1).sum()),
        all=int(hits.all(1).sum()),
        slot_error=maximum,
        mode_changes=changed,
        actions=wire.count,
        seconds=time.perf_counter() - start,
    )


def configure():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def main(name, program, router):
    start = time.perf_counter()
    if not __debug__ or output(name).exists() or state(name).exists():
        raise ValueError("Preserve prior work")
    with gpu() as (run, cg):
        configure()
        spec, order = corpus.attest(program)
        code = {p: sha(p) for p in UNITS}
        system, old, left, right, gate = fixed(router, run.device)
        net = system.net
        codec, _ = corpus.language()
        lookup = lexicon(codec)
        bank = np.memmap(corpus.BANK, dtype="u1", mode="c", shape=(spec["images"], 2, 48, 48))
        views = route.before.bank(left, right, torch.from_numpy(bank), run.device).clone()
        assert torch.isfinite(views).all()
        torch.manual_seed(corpus.SEED)
        candidate = setup(name, net, old)
        inventory = dict(
            language=route.before.count(net),
            initial=old.learned,
            brush=route.before.count(right),
            base=route.before.count(left),
            gate=route.before.count(gate),
        )
        print(name, candidate.learned, inventory, tuple(views.shape), flush=True)
        doc = train(net, candidate, gate, views, spec, order, lookup)
        # Save, restore to a new instance and compare every tensor before validation.
        path = ROOT / (name + ".staging")
        assert not path.exists()
        save_file(candidate.state_dict(), path)
        second = setup(name, net, old).eval().requires_grad_(False)
        second.load_state_dict(load_file(path), strict=True)
        assert all(torch.equal(x, second.state_dict()[k]) for k, x in candidate.state_dict().items())
        check = validation(net, second, gate, views, spec, lookup)
        assert code == {p: sha(p) for p in UNITS} and time.perf_counter() - start < 7200
        print("validation", check, flush=True)
        report = dict(
            code=code,
            arm=name,
            inventory=inventory,
            data=program,
            router=router,
            backbone=CFG,
            control=CONTROL,
            parameters=candidate.learned,
            weights=sha(path),
            bytes=path.stat().st_size,
            seed=corpus.SEED,
            **doc,
            validation=check,
            cost=resources(run, cg, start),
        )
        path.rename(state(name))
        write(output(name), report)
        attest(name, sha(output(name)))
        print(sha(output(name)), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
