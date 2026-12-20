from pathlib import Path
import pytest
import torch

from research.live_layer import measure as m


def test_score_disagreement_and_missing_step():
    q = [(str(i), {"feedback": (4, 6)}, None, torch.zeros(2, 4)) for i in range(7)]
    q = [("plain", a, t, x) for i, a, t, x in q]
    assert m.compare_history(q, q)["passed"]
    changed = q[:-1] + [("plain", {"feedback": (4, 6)}, None, torch.ones(2, 4))]
    r = m.compare_history(q, changed)
    assert not r["passed"] and r["items"][6]["max_error"] == 1
    assert not m.compare_history(q, q[:-1])["passed"]


def test_interleaved_local_reader():
    if not Path(".local/multimodal/base/tokenizer.json").is_file():
        pytest.skip("Pinned local processor")
    from test_live_layer import owners

    a, b = owners()
    a.proc = b.proc = m.project.processor()
    # No edits to scores or early stops. A random model can run to the cap.
    left = m.history(a, True)
    right = m.history(b, True)
    audit = m.compare_history(left, right)
    assert len(audit["items"]) >= 3
    assert all(
        q["same_answer"] and q["map_equal"] and q["scores"] == q["equal"] > 0
        for q in audit["items"]
    )
    assert audit["passed"] == (len(left) == 7)
