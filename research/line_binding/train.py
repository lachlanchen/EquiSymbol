"""One continuation on the archived pointer training schedules. No retrieval or new titles."""

from copy import deepcopy
from hashlib import sha256
from time import perf_counter
import sys

import torch
from safetensors.torch import save

from radial import stream_deictic as space
from radial import stream_spot as spot
from research import train_stream_insertion as insertion
from research import train_stream_deictic as prior
from research import stream_referent_pairs as pairs
from research.stream_legend import read, sha, write
from research.stream_foreign_features import resources
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import panel, transport
from .questions import PUBLIC, PRIVATE

PLAN = "9701ec1e6ae922f7443ffcb6709ee68e55b6c01463fc30ed9a4d2665359489e3"
TITLES = "40bb23ffbf872b722b361886f1db4c02891316f0dfd05908d900ded640e82240"
IMAGES = "e7d70c45ab0c5e7363669a18e20b4e93c9f847257bf75475438d52c39f529d71"
SEED = 8125319
STEPS = 21856
PARAMETERS = 329522
ARMS = ("clean", "guide", "damage", "transport")
BINDINGS = (
    space.__file__,
    spot.__file__,
    insertion.__file__,
    prior.__file__,
    pairs.__file__,
    insertion.data.__file__,
    __file__,
    transport.__file__,
    panel.__file__,
)


def files(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return PUBLIC / (arm + ".json"), PRIVATE / (arm + ".safetensors")


def bindings():
    from pathlib import Path

    code = {str(Path(k).relative_to(Path.cwd())): sha(k) for k in BINDINGS}
    if (
        not __debug__
        or sha(PUBLIC / "protocol.md") != PLAN
        or sha(panel.DESIGN) != TITLES
        or sha(PUBLIC / "images.json") != IMAGES
        or sha(panel.POINTER) != panel.ORIGINAL
    ):
        raise ValueError("Parent or reservation changed")
    return dict(plan=PLAN, inputs=TITLES, photographs=IMAGES, parent=panel.ORIGINAL, files=code)


def verified(arm, pin):
    report, weights = files(arm)
    if not __debug__ or sha(report) != pin:
        raise ValueError("Expected the terminal fit digest")
    obs = read(report)
    assert obs["bindings"] == bindings() and obs["arm"] == arm and obs["steps"] == STEPS
    assert obs["parameters"] == PARAMETERS and obs["weights"] == sha(weights)
    return obs


def schedule(arm, state, position, histories):
    model, teacher, optim, planes, blank, gen, bank, old = state
    t = perf_counter()
    outputs = []
    epoch = len(histories)
    for j, (ids, q, n, label, other) in enumerate(insertion.steps(bank, old, epoch)):
        position += 1
        assert position <= STEPS
        optim.zero_grad(set_to_none=True)
        for group in optim.param_groups:
            group["lr"] = 0.15 * prior.rate(position, STEPS)
        art, c = transport.observation(
            ids, q, n, blank, len(planes), gen, arm in ("damage", "transport")
        )
        gold = art.lift(label)
        opponent = art.lift(other)
        guided = arm in ("guide", "transport")
        if guided:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                ref = teacher(planes[ids], q, n)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(planes[art.ids], art.q, art.lengths)
        nll, match = spot.objective(z, gold)
        if guided:
            aux, outside = transport.target_loss(z, ref, art.address)
        else:
            aux = outside = torch.zeros_like(nll)
        pair = (
            space.SOFT * space.relation(z, gold[:, 0], opponent).sum()
            if opponent is not None
            else z.new_zeros(())
        )
        loss = (nll.sum() + pair + aux.sum()) / len(ids)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite training objective")
        optim.step()
        metrics = torch.stack(
            (
                z.new_tensor(len(ids)),
                nll.detach().sum(),
                match.sum(),
                aux.detach().sum(),
                outside.sum(),
                norm.detach(),
                loss.detach(),
                pair.detach(),
            )
        )
        outputs.append(torch.cat((metrics.double(), c.double())))
        if j == 0 or position % 2000 == 0:
            print(
                "step",
                arm,
                position,
                "mean",
                round(float(loss), 5),
                "peak",
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
    torch.cuda.synchronize()
    matrix = torch.stack(outputs).reshape(-1, 2, 14).cpu()
    assert torch.isfinite(matrix).all()
    report = dict(
        passes=epoch + 1,
        updates=len(outputs),
        seconds=perf_counter() - t,
        order=sha(insertion.data.DATA / f"fit{epoch}.npz"),
        rng=sha256(gen.get_state().cpu().numpy().tobytes()).hexdigest(),
        record=sha256(matrix.numpy().tobytes()).hexdigest(),
    )
    for i, k in enumerate(("insertions", "replay")):
        block = matrix[:, i, :]
        total = block.sum(0)
        r = int(total[0])
        report[k] = dict(
            rows=r,
            nats=float(total[1] / r),
            correct=int(total[2]),
            guidance=float(total[3] / r),
            extra_probability=float(total[4] / r),
            max_norm=float(block[:, 5].max()),
            pair=float(total[7] / r),
            draws={
                key: int(v)
                for key, v in zip(
                    ["positions", "offered", "replacements", "replaced", "inserted", "in_question"],
                    total[8:].tolist(),
                    strict=True,
                )
            },
        )
    assert report["insertions"]["rows"] == 1048576 and report["updates"] == STEPS // 2
    histories.append(report)
    print(
        "finished",
        epoch + 1,
        report["insertions"]["nats"],
        report["replay"]["nats"],
        report["seconds"],
        flush=True,
    )
    return position


def run(arm, pin):
    header, weights = files(arm)
    tmp = weights.with_suffix(".pending")
    if pin != PLAN or any(f.exists() for f in (header, weights, tmp)):
        raise ValueError("Registered new fit required")
    start = perf_counter()
    bound = bindings()
    fileset = panel.original_banks()
    assert STEPS == 4 * read(panel.OLD / "insertion/training.json")["steps"]
    with job(0.70) as ctx:
        assert ctx.master and ctx.world == 1
        before = energy(ctx.gpus)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(SEED)
        gen = torch.Generator(device=ctx.device).manual_seed(SEED)
        teacher = space.Pointer.load(panel.POINTER, panel.ORIGINAL, ctx.device).net
        model = deepcopy(teacher).requires_grad_(True).train()
        assert sum(p.numel() for p in model.parameters()) == PARAMETERS
        planes = torch.as_tensor(panel.planes(), device=ctx.device)
        cells = read(panel.DATA / "interventions/map.json")
        blank = cells.index(" ")
        assert planes[blank, :256].abs().max() == 0 and torch.isfinite(planes).all()
        old = prior.Pages("fit", ctx.device)
        bank = insertion.Insertions("intact", ctx.device)
        optim = torch.optim.AdamW(
            model.parameters(), lr=0.00015, betas=(0.9, 0.96), weight_decay=0.02, fused=True
        )
        state = (model, teacher, optim, planes, blank, gen, bank, old)
        hist = []
        torch.cuda.synchronize()
        ready = perf_counter()
        pos = 0
        for _ in range(2):
            pos = schedule(arm, state, pos, hist)
        assert pos == STEPS
        torch.cuda.synchronize()
        loop = perf_counter() - ready
        after = energy(ctx.gpus)
        assert bindings() == bound and panel.original_banks() == fileset
        result = {k: p.detach().contiguous().cpu() for k, p in model.eval().state_dict().items()}
        assert all(p.isfinite().all() for p in result.values())
        data = save(dict(sorted(result.items())))
        digest = sha256(data).hexdigest()
        assert digest != panel.ORIGINAL
        with tmp.open("xb") as f:
            f.write(data)
        replay = space.Pointer.load(tmp, digest)
        assert all(torch.equal(replay.net.state_dict()[k], v) for k, v in result.items())
        cost = resources(start)
        assert cost["wall_seconds"] < 1800 and cost["allocated"] < 18 * 2**30 and not cost["swap"]
        tmp.rename(weights)
        write(
            header,
            dict(
                bindings=bound,
                parameters=PARAMETERS,
                arm=arm,
                seed=SEED,
                steps=pos,
                training=fileset,
                history=hist,
                loop=loop,
                weights=digest,
                bytes=len(data),
                board=[before, after],
                cost=cost,
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
            ),
        )
        verified(arm, sha(header))
        print(sha(header), cost, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
