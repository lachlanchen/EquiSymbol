"""Continue the prototype-free scalar reader on the existing continuous-print schedule."""

import math
from hashlib import sha256
from time import perf_counter
import sys

import torch
from safetensors.torch import load_file, save_file

from research import train_stream_scalar as initial
from research import train_stream_crop_learning as printed
from research.stream_legend import sha, read, write

HERE = "research/train_stream_scalar_cuts.py"
CODE = initial.CODE
PUBLIC = initial.PUBLIC / "cuts"
LOCAL = initial.LOCAL / "cuts"
CARD = PUBLIC / "fit.json"
PATH = LOCAL / "model.safetensors"
N, FILES, base = initial.N, initial.FILES, initial.base
source, schedule = printed.source, printed.schedule
INITIAL = "eb6fd01924de55fbb406c7775a99134d3a71f93d4c07044b1d583c13f8d5e795"
SEEN = "6cd97eea8092aa72f81e91fbaf12f32101a6c11052bd6f99a7862b758ec326ac"
CONTROL = "7d0fc21425d2f93b8b239b9eff3c34e628327536a1897093c343d16aeb242bd2"
DESIGN = "7edf0a55d4c704d9e717a134cd2195d89a063df6a4fb9e46d145e176b19dc41e"


def binding():
    if sha(PUBLIC / "design.md") != DESIGN:
        raise ValueError("Original design is required")
    initial.verify(INITIAL)
    control = printed.check("cuts", CONTROL, SEEN)
    assert sha(source.CARD) == SEEN
    docs = [
        HERE,
        CODE,
        initial.HERE,
        initial.CARD,
        printed.HERE,
        printed.artifacts("cuts")[0],
        source.CARD,
        schedule.HERE,
        PUBLIC / "design.md",
        schedule.VALID,
    ]
    return {str(p): sha(p) for p in docs}, control["steps"]


def confirm(order, old):
    for k in ("ordered", "rehearsal", "epochs", "steps", "new", "old", "signature"):
        assert order[k] == old[k], k


def verify(pin):
    if not __debug__ or sha(CARD) != pin:
        raise ValueError("Original fit receipt required")
    x = read(CARD)
    assets, control = binding()
    assert x["bindings"] == assets and x["weights"] == sha(PATH) and x["protocol"] == DESIGN
    confirm(x["order"], control)
    return x


def restore(device):
    return initial.restore(device, PATH)


def mixed(net, target_digits, cuts, previous):
    x, mask, labels = cuts
    ordinary, active, single, target, trace = previous
    logits = torch.cat(
        [
            w.flatten(0, 1)
            for w in (net(x[..., : base.FEATURES], mask), net(ordinary, active), net(single))
        ],
        0,
    )
    truth = torch.cat((labels.flatten(), target))
    loss, metrics = initial.objective(logits, truth, target_digits)
    return loss, metrics, trace


def fit(net, train, plan, begin, device):
    stream = printed.old.Sequence(device, fit=True, budget=3072)
    bank = load_file(str(base.FEATURES_DIR / "fit.safetensors"), device=str(device))
    table = initial.index(device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0004, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    before, after = sha256(), sha256()
    audit = torch.zeros(4, device=device, dtype=torch.long)
    meters = torch.zeros(6, device=device, dtype=torch.float64)
    log = []
    total = plan["updates"]
    assert total == 7986 and total <= len(stream.plan)
    started = perf_counter()
    for step, (epoch, ids) in enumerate(schedule.epochs(train), 1):
        schedule.trace(before, epoch, ids)
        width, rows = stream.plan[step - 1]
        printed.old.trace(after, width, rows)
        past = stream.batch(width, rows, bank["frozen"], bank["style"])
        cuts = train.choose(ids)
        rate = 0.4 * printed.old.rate(step, total)
        opt.param_groups[0]["lr"] = rate
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss, metrics, stamp = mixed(net, table, cuts, past)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        audit += stamp
        meters[:3] += metrics
        meters[3] += cuts[1].sum()
        meters[4] += past[3].ne(-100).sum()
        meters[5] = torch.maximum(meters[5], norm.double())
        if step in (1, 64, total) or step % 512 == 0:
            n, h, b, new, old, peak = meters.tolist()
            assert math.isfinite(b + peak) and n == new + old
            elapsed = perf_counter() - started
            log.append(
                dict(
                    step=step,
                    epoch=epoch + 1,
                    lr=rate,
                    correct=int(h),
                    n=int(n),
                    new=int(new),
                    old=int(old),
                    nll=b / n,
                    peak=peak,
                    seconds=elapsed,
                )
            )
            print("step", step, total, round(h / n, 6), round(b / n, 6), round(elapsed, 2), flush=True)
            assert torch.cuda.max_memory_allocated() < 21 * 2**30 and perf_counter() - begin < 5400
            meters.zero_()
    order = dict(
        ordered=before.hexdigest(),
        rehearsal=after.hexdigest(),
        epochs=epoch + 1,
        steps=step,
        new=sum(p["new"] for p in log),
        old=sum(p["old"] for p in log),
        signature=audit.tolist(),
    )
    assert order["ordered"] == plan["order"] and order["new"] == plan["supervised"]
    return order, log


def main(design):
    begin = perf_counter()
    tmp = PATH.with_suffix(".part")
    if not __debug__ or design != DESIGN or any(p.exists() for p in (CARD, PATH, tmp)):
        raise ValueError("Require a first terminal fit with the stated protocol")
    assets, control = binding()
    _, prep, proof = source.validate(SEEN)
    source.numerical()
    LOCAL.mkdir(exist_ok=True)
    with source.job(0.76) as run:
        assert (
            run.world == 1 and "4090" in torch.cuda.get_device_name() and torch.cuda.is_bf16_supported()
        )
        e0 = source.energy(run.gpus)
        torch.manual_seed(schedule.SEED)
        net = initial.restore(run.device).train().requires_grad_(True)
        train, _ = printed.features(prep, run.device)
        order, log = fit(net, train, proof["rule"], begin, run.device)
        confirm(order, control)
        e1 = source.energy(run.gpus)
        state = {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}
        old = load_file(str(initial.PATH))
        changes = {k: int((v != old[k]).sum()) for k, v in state.items()}
        assert changes["out.weight"] > 0 and all(v.isfinite().all() for v in state.values())
        save_file(state, str(tmp))
        clone = initial.restore("cpu", tmp)
        assert all(torch.equal(state[k], z) for k, z in clone.state_dict().items())
        assert binding() == (assets, control) and sha(source.CARD) == SEEN
        cost = source.limits(run, begin)
        tmp.rename(PATH)
        write(
            CARD,
            dict(
                weights=sha(PATH),
                bytes=PATH.stat().st_size,
                order=order,
                protocol=DESIGN,
                bindings=assets,
                parameters=net.sizes(),
                history=log,
                initial=INITIAL,
                control=CONTROL,
                observations=SEEN,
                before=e0,
                after=e1,
                differences=changes,
                seed=schedule.SEED,
                framework=torch.__version__,
                cost=cost,
            ),
        )
        print(sha(CARD), order, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
