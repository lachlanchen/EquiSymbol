"""A stop and two real paths that share the first four marks. No learned weights."""

import sys
from pathlib import Path
import torch

from equisymbol.visual_dialogue import (
    ink_prediction as old,
    proper_prediction as new,
    surface,
)
from research.visual_dialogue import common as c
from . import oracle


def scenario():
    levels = old.Hierarchy.load()
    index = surface.partner()
    words = index.joint.alphabet.words
    actions = len(index.offset) - 1, words.index(b"book"), words.index(b"books")
    assert actions == (151644, 2190, 12110) and index.stops[-1] == 151645
    counts = (334, 333, 333)
    groups = tuple(
        oracle.local_labels(g.key.numpy(), actions) for g in levels.groups
    ) + ((0, 1, 2),)
    assert groups == ((0, 1, 1),) * 3 + ((0, 1, 2),)
    answer = oracle.optimum(counts, groups)
    assert answer["shift"]
    p = torch.tensor(counts, dtype=torch.double) / sum(counts)
    labels = torch.tensor(actions)

    def table(x):
        scores = torch.full((3, len(levels.order)), -100.0, dtype=torch.float64)
        scores[:, labels] = x.log()
        return scores

    def expected(mass, func):
        g = func(table(mass), table(p), labels, levels)[1]
        m = p @ g
        tail = m.clone()
        tail[labels] = 0.0
        assert torch.isfinite(m).all() and tail.abs().sum() < 1e-35
        return m[labels]

    q = torch.tensor(answer["q"], dtype=torch.float64)
    old_true = expected(p, old.values_and_gradient)
    old_fit = expected(q, old.values_and_gradient)
    new_true = expected(p, new.values_and_gradient)
    new_fit = expected(q, new.values_and_gradient)
    assert old_true.abs().max() > 0.001 and new_fit.abs().max() > 0.001
    assert new_true.abs().max() < 1e-14 and old_fit.abs().max() < 1e-12
    return dict(
        support=["close", "book", "books"],
        compact_indices=actions,
        feedback=[151645, *actions[1:]],
        groups=groups,
        alphabet=len(levels.order),
        other_logits=-100.0,
        p=p.tolist(),
        affinity_optimum=answer,
        power_optimum=p.tolist(),
        mean_logit_derivative=dict(
            affinity_at_p=old_true.tolist(),
            affinity_at_q=old_fit.tolist(),
            power_at_p=new_true.tolist(),
            power_at_q=new_fit.tolist(),
        ),
    )


def main(proof):
    torch.set_num_threads(1)
    source = Path("research/formal/CalibratedInk.lean")
    a = c.BASE / "fair-ink"
    info = c.read(a / "proof.json", proof)
    c.check(source, info["modules"][str(source)]["source"])
    bound = c.pins(
        [
            source,
            a / "proof.json",
            Path("research/fair_ink/oracle.py"),
            Path("research/fair_ink/example.py"),
            c.M / "surface.py",
            c.M / "ink_prediction.py",
            c.M / "proper_prediction.py",
        ]
    )
    print(
        c.save(
            a / "example.json",
            dict(
                bindings=bound,
                note="A constructed three-action population in the deployed alphabet. No answer frequency claim.",
                **scenario(),
            ),
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
