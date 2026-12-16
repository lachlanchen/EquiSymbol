"""Check original rare drawings and explicitly counterfactual last-group labels."""

from collections import defaultdict
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import load_file
from radial.glyph_law import DIRECT, FAN
from research.emit_stream_inline import receipt
from research.glyph_law.student import engine as f, check
from research.stream_legend import read, sha, write

RULE = "8478c0b0b208849813eafc8a868ee9b6f2899fa5fbece91a045a2c6605ad5bf2"
FIRST = "23b27d35621852be8a4d94123031fe81acaa611799dd850f0141852c97991474"
RESULT = f.PUBLIC / "rare.json"


def addresses(batches, counts):
    collect = {"groups": {}, "rare": {}}
    examined = 0
    for k in range(min(len(batches.plan.batch), 1024)):
        for lane in (0, 1):
            examined += 1
            _, y = batches.archive.pack(batches.plan, k, lane)
            flat = y.reshape(-1, y.shape[-1])
            pos = np.flatnonzero(flat[:, 0] == f.learn.pen.DRAW)
            keys = batches.labels[flat[pos, 1]]
            assert np.all(keys >= 0)
            history = counts[keys]
            for scheme, mask, code in (
                ("groups", keys >= DIRECT, (keys - DIRECT) // FAN),
                ("rare", (history >= 1) & (history <= 8), keys),
            ):
                keep = collect[scheme]
                if len(keep) == 16:
                    continue
                where = np.flatnonzero(mask)
                first = np.unique(code[where], return_index=True)[1]
                for z in where[np.sort(first)]:
                    i, j = divmod(int(pos[z]), y.shape[1])
                    keep.setdefault(int(code[z]), (k, lane, i, j, int(keys[z]), int(history[z])))
                    if len(keep) == 16:
                        break
            if all(len(t) == 16 for t in collect.values()):
                return collect, examined
    return collect, examined


@torch.no_grad()
def extract(data, collect, student, teacher):
    by_batch = defaultdict(set)
    observations = {}
    for group in collect.values():
        for at in group.values():
            by_batch[at[:2]].add(at)
    for (k, lane), addresses in by_batch.items():
        b, index, labels, _ = f.sample(data, k, lane)
        for at in sorted(addresses):
            _, _, i, j, label, _ = at
            assert labels[index == (i * b.event.size(1) + j)].item() == label
            row = slice(i, i + 1)
            cut = b._replace(
                history=type(b.history)(*(field[row] for field in b.history)),
                **{k: v[row] for k, v in b._asdict().items() if k != "history"},
            )
            ix = torch.tensor([j])
            one = f.logits(student, cut, ix).hidden
            two = f.logits(teacher, cut, ix, clean=True).hidden
            observations[at] = (one, two)
    return observations


def main():
    if not __debug__ or RESULT.exists() or sha(f.PUBLIC / "rare-probe.md") != RULE:
        raise RuntimeError("Check prospectivity and preserve earlier releases")
    f.src.bounds(8, False)
    start = perf_counter()
    root = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    assert sha(f.AUDIT) == FIRST
    core = read(f.AUDIT)
    assert core["engine"] == f.pins() and core["code"] == sha(check.__file__)
    cert = f.source()
    plan, meta = f.order()
    assert meta == core["schedule"] and cert == core["source"]
    data = f.old.Batches.open(plan, "cpu")
    student, teacher = f.initialized(cert, "cpu", True)
    assert f.src.state(student) == core["initial"]
    counts = load_file(str(f.src.atlas.TABLE))["counts"].numpy()
    assert not counts[-97:].sum() and counts.sum() == 564935430
    groups, examined = addresses(data, counts)
    observations = extract(data, groups, student, teacher)
    del data
    arms = {}
    for name, group in groups.items():
        rows = list(group.values())
        if not rows:
            arms[name] = dict(rows=[], shortage=16)
            continue
        h, t = (torch.cat(tensors) for tensors in zip(*(observations[v] for v in rows), strict=True))
        truth = torch.tensor([r[-2] for r in rows])
        authentic = check.compare(student.paint, teacher.paint, h.detach().requires_grad_(), t, truth)
        probe = check.compare(
            student.paint,
            teacher.paint,
            h.detach().requires_grad_(),
            t,
            torch.full_like(truth, len(counts) - 1),
        )
        arms[name] = dict(
            rows=rows, shortage=16 - len(rows), authentic=authentic, counterfactual_final_label=probe
        )
    cost = receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        RESULT,
        dict(
            probe=RULE,
            first=FIRST,
            code=sha(__file__),
            examined_halves=examined,
            census=dict(
                classes=len(counts),
                positive=int(np.count_nonzero(counts)),
                last_group=int(counts[-97:].sum()),
                singleton_actions=int(counts[:DIRECT].sum()),
                all_actions=int(counts.sum()),
            ),
            columns=["step_zero_based", "half", "row", "position", "picture", "frequency"],
            arms=arms,
            unique=len(observations),
            cost=cost,
        ),
    )
    print("terminal", sha(RESULT), [len(v) for v in groups.values()], cost, flush=True)


if __name__ == "__main__":
    main()
