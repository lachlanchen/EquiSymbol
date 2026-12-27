"""Match the same adaptive writer with an independent jump and a folded head."""

import sys
from hashlib import sha256
import time
import numpy as np
import torch
from safetensors.torch import save

from equisymbol.reading_on import model as m
from . import study as o, course as k
from .study import c, s


def stats(records, wall, step, batch, epoch, examples, decisions):
    flat = torch.stack(records).float().cpu().numpy()
    assert np.isfinite(flat).all()
    record = dict(
        epoch=epoch,
        batch=batch,
        step=step,
        examples=examples,
        decisions=decisions,
        wall=wall,
        mean_nats=float(flat[:, 0].sum() / flat[:, 1].sum()),
        max_grad=float(flat[:, 2].max()),
        rate=float(flat[-1, 3]),
        peak=torch.cuda.max_memory_allocated(),
    )
    print(
        step,
        "steps",
        examples,
        "views",
        round(record["mean_nats"], 5),
        "nats",
        round(wall, 3),
        "s",
        record["peak"] >> 20,
        "MiB",
        flush=True,
    )
    return record


@torch.inference_mode()
def recall(net, room, probe):
    x, n, q, y, mask = probe
    encoded = m.features(room.reader.language, room.basis, x, n, q)
    ll = net(room.basis, x, y, encoded)
    assert torch.isfinite(ll).all()
    greedy = net.generate(room.basis, x, encoded, limit=8)
    return (ll[mask] if ll.ndim == 2 else ll).cpu(), greedy[:, :, :3].cpu()


def main(arm, pin):
    assert arm in o.FITS
    t, bound = o.begin(arm, o.R / "fit.py", o.path("preflight"), *k.SOURCES, gpu=True)
    pre = o.read("preflight", pin)
    assert pre["updates"] == 0
    start = s.energy()
    roster = o.read("roster", pre["roster"])
    room = k.classroom(roster, pre)
    lessons = k.Lessons.get(roster)
    fit(
        arm,
        pin,
        t,
        bound,
        start,
        pre,
        roster,
        room,
        lessons,
        lessons.create(arm, room.device),
        room.writer,
    )


def fit(
    arm,
    pin,
    t,
    bound,
    start,
    pre,
    roster,
    room,
    lessons,
    net,
    restore,
    reports=o,
    provenance=None,
):
    """The same ordered two passes for per-step or whole-response likelihoods."""
    plan = lessons.plan()
    steps = sum(map(len, plan))
    expected = pre["arms"][arm]
    dims = k.dimensions(net, room.reader)
    assert expected["parameters"] == dims and expected["initial"] == k.weight_hash(net)
    assert lessons.sizes == pre["epoch"] and lessons.decisions == pre["decisions"]
    params = list(net.parameters())
    opt = torch.optim.AdamW(
        params, lr=k.LEARN, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=True
    )
    assert all(p.requires_grad for p in params)
    torch.manual_seed(k.SEED + 73)
    logs = []
    step = 0
    rounds = []
    total_decisions = total_seen = source = actual_source = target = 0
    torch.cuda.synchronize()
    clock = time.perf_counter()
    for epoch, groups in enumerate(plan, 1):
        order = sha256()
        rows = 0
        cells = 0
        assert np.array_equal(np.sort(np.concatenate(groups)), lessons.ids)
        records = []
        net.train()
        for j, ix in enumerate(groups, 1):
            order.update(len(ix).to_bytes(4, "little") + ix.astype("<i4").tobytes())
            x, n, q, y, mask = lessons.batch(ix, room.device)
            source += x.numel()
            target += y.numel()
            r = lessons.rows[ix]
            actual_source += int(r[:, 1:3].sum()) + 3 * len(r)
            cells += int(r[:, 3].sum()) + len(r)
            rows += len(r)
            rate = k.lr(step, steps)
            opt.param_groups[0]["lr"] = rate
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                enc = m.features(room.reader.language, room.basis, x, n, q)
                ll = net(room.basis, x, y, enc)
                weight = mask.sum()
                nll = -(ll * mask).sum() if ll.ndim == 2 else -ll.sum()
                loss = nll / weight
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            records.append(
                torch.stack(
                    (nll.detach(), weight, norm.detach(), norm.new_full((), rate))
                )
            )
            if step == 1 or step % 250 == 0 or j == len(groups):
                torch.cuda.synchronize()
                end = time.perf_counter() - clock
                logs.append(
                    stats(
                        records,
                        end,
                        step,
                        j,
                        epoch,
                        total_seen + rows,
                        total_decisions + cells,
                    )
                )
                records.clear()
        assert cells == lessons.decisions and rows == len(lessons.ids)
        rounds.append(
            dict(
                epoch=epoch,
                order=order.hexdigest(),
                updates=len(groups),
                sizes=lessons.sizes,
                decisions=cells,
                views=rows,
            )
        )
        total_seen += rows
        total_decisions += cells
    assert step == steps and total_seen == k.EPOCHS * roster["schedule"]
    torch.cuda.synchronize()
    training = time.perf_counter() - clock
    random = c.digest(torch.cuda.get_rng_state().cpu().numpy().tobytes())
    final = k.weight_hash(net)
    assert final != expected["initial"] and not any(
        p.grad is not None for p in room.reader.parameters()
    )
    for p in params:
        assert torch.isfinite(p).all()
    torch.set_float32_matmul_precision("highest")
    probe = lessons.batch(np.arange(4), room.device)
    answer = recall(net.eval(), room, probe)
    path = reports.W / (arm + ".safetensors")
    files = {
        path.name: c.install(
            path,
            lambda f: f.write(
                save(
                    {
                        name: v.detach().cpu().contiguous()
                        for name, v in net.state_dict().items()
                    }
                )
            ),
        )
    }
    repeat = restore(arm, path, files[path.name])
    replay = recall(repeat, room, probe)
    assert final == k.weight_hash(repeat) and all(
        torch.equal(x, y) for x, y in zip(answer, replay, strict=True)
    )
    checks = [c.digest(x.numpy().tobytes()) for x in answer]
    print(arm, "restored", final, "total", dims, flush=True)
    reports.publish(
        arm,
        t,
        bound,
        preflight=pin,
        roster=pre["roster"],
        files=files,
        parameters=dims,
        initial=expected["initial"],
        shared=expected["shared"],
        final=final,
        reader=o.TRANSFER,
        examples=total_seen,
        decisions=total_decisions,
        steps=step,
        passes=rounds,
        random=random,
        seconds=training,
        views_per_second=total_seen / training,
        checksum=checks,
        source=actual_source,
        padded_source=source,
        padded_target=target,
        weight_bytes=path.stat().st_size,
        optimizer=dict(
            method="AdamW",
            maximum=k.LEARN,
            final=k.RATE,
            clip=1,
            precision="bfloat16 autocast with float32 probabilities",
        ),
        seed=k.SEED,
        board=s.measure(start),
        logs=logs,
        **(provenance or {}),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
