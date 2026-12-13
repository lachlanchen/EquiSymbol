"""Continue the visual pointer from the same state on matched insertion pairs."""

from __future__ import annotations

import sys
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import load_file

from radial.stream_deictic import Reader, Pointer, relation, SOFT
from radial.stream_spot import objective
from research import prepare_stream_insertion as data
from research import train_stream_deictic as prior
from research import check_stream_insertion as audit
from research.stream_writing_draws import gpu, resources
from research.stream_legend import sha, read, write

PARENT = "058f09850e2f65724803a02887062e4fceb7055a0387dd105b3e7cdd2a55d296"
ARMS = ("shuffled", "intact")
SEED = 841603
PASSES = 2
SOURCES = (
    __file__,
    data.__file__,
    prior.__file__,
    audit.__file__,
    *prior.FILES,
    "research/stream_writing_draws.py",
)


def receipt(arm):
    if arm not in ARMS:
        raise ValueError("Unknown intervention")
    return data.PUB / (arm + ".json")


def path(arm, epoch):
    receipt(arm)
    if not 1 <= epoch <= PASSES:
        raise ValueError("Invalid pass")
    return data.ROOT / f"{arm}-{epoch}.safetensors"


def program():
    from pathlib import Path

    return {str(Path(p).resolve().relative_to(Path.cwd())): sha(p) for p in SOURCES}


def verify(arm, pin):
    if not pin or not __debug__ or sha(receipt(arm)) != pin:
        raise ValueError("Missing or changed terminal fit")
    cfg = read(receipt(arm))
    assert cfg["arm"] == arm and cfg["parent"] == PARENT and cfg["sources"] == program()
    assert sha(data.DATA_DOC) == cfg["data"] and sha(audit.AUDIT) == cfg["audit"]
    assert cfg["steps"] == read(data.DATA_DOC)["steps"] * 2 * PASSES
    assert len(cfg["epochs"]) == PASSES and cfg["resources"]["swap"] == 0
    for i, e in enumerate(cfg["epochs"], 1):
        assert sha(path(arm, i)) == e["weight"]
        assert e["training"]["rows"][0] == data.N
    return cfg


def restore(arm, pin, device):
    info = verify(arm, pin)
    return Pointer.load(path(arm, PASSES), info["epochs"][-1]["weight"], device=device)


class Insertions:
    def __init__(self, arm, device):
        if arm not in ARMS:
            raise ValueError("Unregistered bank")
        with np.load(data.FIT) as d:
            rows = d["row"].astype(np.int64)
            self.words = torch.as_tensor(d[arm].astype(np.int64), device=device)
        assert len(rows) == data.N
        self.length = rows[:, 1]
        self.info = torch.as_tensor(rows, device=device)
        self.index = torch.arange(96, device=device)

    def tasks(self, epoch):
        schedule = data.schedule(SEED + epoch, self.length)
        order = torch.as_tensor(np.concatenate([r for _, r in schedule]), device=self.info.device)
        i = 0
        for width, members in schedule:
            b = self.info.index_select(0, order[i : i + len(members)])
            i += len(members)
            e = b[:, 0:1] + self.index[None, :width]
            sample = self.words[e.clamp_max(len(self.words) - 1)]
            yield sample, b[:, 1], b[:, 1], b[:, None, 2:], None


def steps(new, old, epoch):
    reuse = iter(old.tasks(epoch, "paired"))
    for x in new.tasks(epoch):
        yield x
        try:
            yield next(reuse)
        except StopIteration as exc:
            raise RuntimeError("Replay ended before the new epoch") from exc


def run(network, opt, bank, replay, epoch, vision, total, offset):
    t = perf_counter()
    network.train()
    statistics = []
    counts = [0, 0]
    for i, (words, q, n, answers, negative) in enumerate(steps(bank, replay, epoch)):
        opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:
            g["lr"] = 0.25 * prior.rate(i + 1 + offset, total)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores = network(vision[words], q, n)
        base = objective(scores, answers)[0]
        term = 0 if negative is None else SOFT * relation(scores, answers[:, 0], negative).sum()
        loss = (base.sum() + term) / len(words)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(network.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        counts[i % 2] += len(words)
        statistics.append(
            torch.stack((base.detach().double().sum(), n.double().sum(), norm.detach(), loss.detach()))
        )
        if not (i + 1) % 1024:
            print(
                "pass",
                epoch + 1,
                i + 1,
                round(float(loss.detach()), 6),
                round(perf_counter() - t, 1),
                flush=True,
            )
    stats = torch.stack(statistics).reshape(-1, 2, 4)
    assert torch.isfinite(stats).all() and counts[0] == data.N
    return dict(
        rows=counts,
        updates=len(statistics),
        nats=[float(stats[:, j, 0].sum()) / counts[j] for j in range(2)],
        positions=[int(stats[:, j, 1].sum()) for j in range(2)],
        gradient=float(stats[:, :, 2].max()),
        seconds=perf_counter() - t,
    )


def main(arm, pin, confirmed):
    t = perf_counter()
    if receipt(arm).exists() or any(path(arm, n).exists() for n in range(1, PASSES + 1)):
        raise RuntimeError("Preserve the original weights")
    with gpu() as (ctx, cg):
        source = program()
        doc = audit.verify(pin, confirmed)
        old = prior.verify(PARENT)
        prior.check(data.PRIOR)
        selected = old["arms"]["paired"]
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(SEED)
        model = Reader()
        model.load_state_dict(load_file(str(prior.snap("paired", selected["selected"]))), strict=True)
        model.to(ctx.device)
        rehearsal = prior.Pages("fit", ctx.device)
        val = prior.Pages("dev", ctx.device)
        fresh = Insertions(arm, ctx.device)
        planes = torch.as_tensor(
            np.concatenate((np.load(data.DATA / "plane.npy"), np.load(data.PLANE))), device=ctx.device
        )
        assert torch.isfinite(planes).all()
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.00025, betas=(0.9, 0.96), weight_decay=0.02, fused=True
        )
        params = sum(t.numel() for t in model.parameters())
        assert params == old["parameters"]
        total = PASSES * 2 * doc["steps"]
        ctrl = prior.run(model, "paired", val, planes, 0)
        print(arm, params, len(planes), ctrl, flush=True)
        outputs = []
        current = 0
        for e in range(PASSES):
            stats = run(model, opt, fresh, rehearsal, e, planes, total, current)
            current += stats["updates"]
            assert current == 2 * doc["steps"] * (e + 1)
            filename = path(arm, e + 1)
            digest = prior.save(model, filename)
            restored = Reader()
            restored.load_state_dict(load_file(str(filename)), strict=True)
            assert all(
                torch.equal(a.cpu(), b)
                for a, b in zip(model.parameters(), restored.parameters(), strict=True)
            )
            test = prior.run(restored.to(ctx.device), "paired", val, planes, 0)
            row = dict(training=stats, validation=test, weight=digest, bytes=filename.stat().st_size)
            print("snapshot", e + 1, row, flush=True)
            write(filename.with_suffix(".json"), row)
            outputs.append(row)
        assert current == total and source == program() and perf_counter() - t < 7200
        write(
            receipt(arm),
            dict(
                arm=arm,
                sources=source,
                parent=PARENT,
                initial=selected["weight"],
                parameters=params,
                data=pin,
                audit=confirmed,
                steps=current,
                seed=SEED,
                base=ctrl,
                epochs=outputs,
                resources=resources(ctx, cg, t),
            ),
        )
        verify(arm, sha(receipt(arm)))
        print(sha(receipt(arm)), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
