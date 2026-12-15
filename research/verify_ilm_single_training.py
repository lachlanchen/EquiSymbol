"""Decode every original UTF-8 training pair and check both action streams."""

from collections import Counter
from hashlib import sha256
import sys
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import load_file

from research import issue_ilm_singles as issue, train_ilm_singles as fit
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt
from radial.ilm import singles

CHECK = issue.BASE / "training-check.json"


def verify_inputs():
    teacher, rows, index = fit.books.load()
    stats, _ = teacher.pack(rows)
    assert len(rows) == len(index) == 129440
    end = fit.train.d.END
    by_code = Counter()
    numbers = Counter()
    ids = set()
    for window, steps, keys in fit.buckets(stats, 0):
        x, y = teacher.pack(rows[keys], window, steps)
        revised, delta = singles.relabel(x, y)
        assert np.array_equal(y[~delta], revised[~delta])
        for j, num in enumerate(keys):
            row = int(num)
            assert row not in ids
            ids.add(row)
            prompt, output = teacher.reference(rows[num])
            assert x[j, : len(prompt)].tolist() == prompt
            actions = int(stats[num, 0])
            assert (y[j, actions:, 0] == 5).all()
            out = []
            for pos, (verb, pic, a, b) in enumerate(y[j, :actions].tolist()):
                expected = False
                if verb == 0:
                    out.append(pic)
                    if pic in prompt:
                        first = prompt.index(pic)
                        expected = True
                        assert revised[j, pos].tolist() == [1, 0, first, first]
                        by_code[("space" if pic == 32 else "ascii" if pic < 128 else "other")] += 1
                        numbers["repeated"] += int(prompt.count(pic) > 1)
                        numbers["at_start"] += int(pos == 0)
                elif verb == 1:
                    assert 0 <= a <= b < len(prompt) and all(z < end for z in prompt[a : b + 1])
                    out.extend(prompt[a : b + 1])
                    numbers["original_lifts"] += 1
                else:
                    assert verb == 2 and pos == actions - 1
                    out.append(end)
                assert bool(delta[j, pos]) == expected
            assert out == output
            numbers.update(requests=1, sources=len(prompt), targets=len(output), actions=actions)
        numbers["replacements"] += int(delta.sum())
    assert ids == set(range(len(rows))) and numbers["replacements"] == sum(by_code.values())
    return stats, numbers, by_code


def main(a, b):
    t = perf_counter()
    root = cpu()
    if CHECK.exists():
        raise FileExistsError(CHECK)
    signatures = issue.matching(a, b)
    stats, numbers, by_code = verify_inputs()
    print("physical counts", numbers, by_code, flush=True)
    weights = fit.pen.Writer.load(fit.WRITER).model
    base = singles.named(weights)
    start = {k: p.detach().clone() for k, p in base.items()}
    initial = sha256(singles.exported(weights)).hexdigest()
    fixed = fit.frozen(weights)
    plans = [fit.buckets(stats, k) for k in range(3)]
    outputs = {}
    for arm in fit.ARMS:
        card, file = fit.files(arm)
        table = read(card)
        assert table["initial"] == initial and table["untouched"] == fixed
        assert table["updates"] == sum(map(len, plans))
        assert table["assets"] == fit.train_assets()
        assert table["trainable"] == sum(x.numel() for x in base.values())
        state = load_file(str(file))
        assert set(state) == set(base)
        singles.apply(weights, file, signatures[arm])
        assert fit.frozen(weights) == fixed
        assert sha256(singles.exported(weights)).hexdigest() == signatures[arm]
        changed = {k: int((v != start[k]).sum()) for k, v in state.items()}
        assert all(torch.equal(v, base[k]) for k, v in state.items())
        for record, batches in zip(table["passes"], plans, strict=True):
            assert record["order"] == fit.digest(batches)
            assert record["eligible"] == numbers["replacements"]
            assert record["converted"] == (numbers["replacements"] if arm == "single" else 0)
            assert record["actions"] == record["tally"][0] == numbers["actions"]
            assert record["tally"][1] == numbers["original_lifts"] + record["converted"]
            assert record["requests"] == numbers["requests"] and record["sources"] == numbers["sources"]
        outputs[arm] = dict(sha=sha(card), weights=signatures[arm], changed_values=changed)
    cost = receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 2700
    write(
        CHECK,
        dict(
            code=sha("research/verify_ilm_single_training.py"),
            initial=initial,
            frozen=fixed,
            per_pass=numbers,
            kind=by_code,
            arms=outputs,
            cost=cost,
        ),
    )
    print("verified", sha(CHECK), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
