import numpy as np
import torch
from radial.stream_expansion import Expansion, MODES
from research.score_stream_expansion import choose, evaluate, emit
from types import SimpleNamespace


def test_selection_cutoff():
    total = 200
    metrics = {k: dict(primary={"total": total, "correct": total - i}) for i, k in enumerate(MODES)}
    params = {k: dict(total=sum(p.numel() for p in Expansion(k).parameters())) for k in MODES}
    assert choose(metrics, params)["choice"] == "projected"
    for m in MODES[1:]:
        metrics[m]["primary"]["correct"] -= 1
    assert choose(metrics, params)["choice"] == "ordinary"


def test_all_cells_and_missing():
    seq = SimpleNamespace(
        device="cpu",
        plan=[(3, None)],
        corpus=torch.ones(4),
        read=lambda w, i: (
            torch.tensor([[0, 1, 2], [-100, -100, -100]]),
            torch.tensor([[True, True, True], [True, False, False]]),
        ),
        locations=lambda w, i: torch.tensor([[0, 1, 2], [3, 3, 3]]),
    )
    x = torch.zeros(34841, 384)
    has = torch.zeros(34841, dtype=torch.bool)
    has[0] = has[1] = True
    y, seen, _ = emit(seq, x, has, Expansion("ordinary").eval(), None)
    assert y.shape == (4, 4) and seen.tolist() == [True, True, False, False]
    refs = np.array([[0, 0, 0, 0], [4, 5, 0, 0], [6, 0, 0, 0], [7, 0, 0, 0]], dtype=np.uint16)
    guess = refs.copy()
    guess[1, 1] = 0
    got = evaluate(
        guess,
        refs,
        {"offset": np.array([0, 2]), "n": np.array([2, 2])},
        seen,
        np.array([True, True, True, False]),
    )
    assert got["pieces"]["edit"] == 1 and got["pieces"]["whole"] == 1
    assert got["primary"] == {"correct": 2, "total": 3} and got["all_visible_required"]["correct"] == 1
