"""Project only to the live layer with the released writing weights. No new LM fit."""

from pathlib import Path
from tempfile import TemporaryDirectory
from safetensors.torch import save_file, load_file
import torch

from equisymbol.visual_dialogue import lookback as eye
from research.follow_ink import machine as m, freeze, project, learning
from .study import start, seal, PREFIX, WRITE, FIT, R, W, f, c


def edges(states, index):
    """Include the *input* of the final stop step, never its emitted label."""
    return states.flatten(0, 1).index_select(0, index.emit)


def middle(trunk, x, pos):
    # Reproduce the upper-stack projection through the entrance of LOOK.
    lm = trunk.language_model
    rotary = lm.rotary_emb(x, pos[1:])
    clock = torch.arange(x.shape[1], device=x.device)
    for i in range(eye.SOURCE, eye.LOOK):
        x = lm.layers[i](
            x,
            position_embeddings=rotary,
            position_ids=pos[0],
            attention_mask=None,
            use_cache=False,
            cache_position=clock,
        )
    return x


def verify(trunk, update, x, pos, index, part):
    ref = []

    def collect(layer, args):
        ref.append(edges(args[0], index).clone())

    h = trunk.language_model.layers[eye.LOOK].register_forward_pre_hook(
        collect, prepend=True
    )
    try:
        learning.complete(trunk, update, x, pos, index)
    finally:
        h.remove()
    if len(ref) != 1 or not torch.equal(ref[0], part):
        raise ValueError("Prefix cut differs from the original full path")


@torch.inference_mode()
def project_cases(prefix, meta, folder):
    bank = project.Bank(prefix["projection"])
    rows, steps = bank.rows, bank.steps
    if len(rows) != 13888 or len(steps) != 868 or meta["prefix"] != PREFIX:
        raise ValueError("Incomplete training set")
    lengths = torch.tensor([len(r["y"]) for r in rows], dtype=torch.long)
    states = torch.empty(int(lengths.sum()), 2048, dtype=torch.bfloat16)
    offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
    hardware = {}
    seen = set()
    checks = 0
    with m.restore(hardware) as trunk:
        state = load_file(FIT / "reader.safetensors")
        update = eye.Update(trunk)
        update.load_state_dict(state, strict=True)
        del state
        update.eval().requires_grad_(False).to(trunk.device)
        started = m.now()
        stride = freeze.blocks.STRIDE
        for base in range(0, len(steps), stride):
            subseq = steps[base : base + stride]
            name = freeze.blocks.file(base)
            with freeze.blocks.reader(
                project.MEM / name, prefix["files"][name], base, subseq
            ) as fd:
                for i, groups in enumerate(subseq, base):
                    for j, g in enumerate(groups):
                        data, x, pos = freeze.recover(fd, trunk, bank, i, j, g)
                        index = learning.positions(data, x.shape[1], trunk.device)
                        with update.writer.apply_to(trunk):
                            part = edges(middle(trunk, x, pos), index)
                        if j == 0 and i % 128 == 0:
                            verify(trunk, update, x, pos, index, part)
                            checks += 1
                        part = part.to("cpu")
                        cursor = 0
                        for r in g:
                            a, b = offsets[r : r + 2].tolist()
                            if (
                                r in seen
                                or b - a < 2
                                or len(rows[r]["locations"]) != b - a - 1
                            ):
                                raise ValueError("Training address mismatch")
                            states[a:b] = part[cursor : cursor + b - a]
                            cursor += b - a
                            seen.add(r)
                        if cursor != len(part):
                            raise ValueError("Extra decision")
                    if i % 100 == 0:
                        print(
                            "states",
                            i,
                            len(seen),
                            round(m.now() - started, 2),
                            flush=True,
                        )
        elapsed = m.now() - started
    if (
        len(seen) != len(rows)
        or checks != 7
        or any(not x.isfinite().all() for x in states.split(4096))
    ):
        raise ValueError("Missing or invalid decision state")
    save_file(dict(states=states, lengths=lengths), folder / "queries.safetensors")
    return dict(
        queries=len(rows),
        decisions=len(states),
        content=int((lengths - 1).sum()),
        longest=int(lengths.max()),
        hardware=hardware,
        seconds=elapsed,
        checked_batches=checks,
        bytes=(folder / "queries.safetensors").stat().st_size,
        file=c.sha(folder / "queries.safetensors"),
    )


def run():
    tick = start("queries", 20)
    prefix = f.receipt("prefix", PREFIX)
    chosen = f.receipt("write", WRITE)
    c.check(FIT / "reader.safetensors", chosen["weights"])
    if chosen["bindings"] != freeze.bound() or prefix["bindings"] != freeze.bound():
        raise ValueError("Writer training lineage mismatch")
    W.mkdir(exist_ok=True, parents=True)
    if (W / "queries.safetensors").exists():
        raise FileExistsError(W)
    with TemporaryDirectory(dir=W) as name:
        result = project_cases(prefix, chosen, Path(name))
        (Path(name) / "queries.safetensors").rename(W / "queries.safetensors")
    seal(
        "queries",
        tick,
        [
            R / "extract.py",
            FIT / "reader.safetensors",
            FIT / "fit.json",
            f.E / "prefix.json",
            f.E / "write.json",
            *freeze.bound(),
        ],
        prefix=PREFIX,
        write=WRITE,
        **result,
    )


if __name__ == "__main__":
    run()
