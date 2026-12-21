"""Verify that the entire training loop preceding serialization is unchanged."""

from pathlib import Path
import ast
import pytest
import torch

from research.interval_fibres import train, repeated, recover
from equisymbol import interval_numerics as strict


def actions(fn):
    tree = ast.parse(Path(fn).read_text())
    body = next(n for n in tree.body if getattr(n, "name", None) == "run")
    worker = next(k for k in body.body if isinstance(k, ast.With))
    first = []
    for stmt in worker.body:
        # Test all operations up to the original output boundary.
        if (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == "files"
        ):
            break
        first.append(ast.dump(stmt))
    else:
        raise AssertionError("missing export")
    return first


def test_code_identity():
    assert (
        repeated.step is train.step
        and repeated.optimizer is train.optimizer
        and repeated.export is train.export
    )
    a = actions(train.__file__)
    assert a == actions(repeated.__file__) and len(a) > 20


def test_policy_restored(monkeypatch):
    prior = torch.get_deterministic_debug_mode()
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    strict.prepare()
    with pytest.raises(ValueError), strict.scores():
        assert torch.are_deterministic_algorithms_enabled()
        raise ValueError("exit")
    assert torch.get_deterministic_debug_mode() == prior
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "invalid")
    with pytest.raises(RuntimeError):
        strict.prepare()


def test_detect_precision():
    x = torch.tensor([[1.0, 0.0, -torch.inf], [0.0, 1.0, 2.0]])
    y = x.clone()
    y[0, 0] += 0.1
    y[1, 1] += 1.0e-6
    r = recover.compare(x, y)
    assert r["different_winners"] == 0 and r["failed"] == 1 and r["changed"] == 2
    with pytest.raises(AssertionError):
        recover.compare(x, y.nan_to_num())
