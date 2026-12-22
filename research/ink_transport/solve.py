"""Two triangular changes of basis and one symmetric eigensystem.

Every parameter of both fits is a function of the same centred moments.
No training examples are revisited for selecting directions or shrinkage.
"""

from time import perf_counter

import torch
from .moments import sym


def below(L, C):
    return torch.linalg.solve_triangular(L, C, upper=False)


def above(L, C):
    return torch.linalg.solve_triangular(L.T, C, upper=True)


def product(A, B):
    return (A * B.T).sum()


def deviation(actual, expected):
    return float((actual - expected).abs().max() / (1 + expected.abs().max()))


def evaluate(stats, G, params, lam):
    x, d = stats["mean"].chunk(2)
    left, right, bias = [params[key].double() for key in ("left", "right", "bias")]
    shift = bias + (x @ left) @ right - d
    intercept_penalty = shift @ G @ shift
    target = product(G, stats["dd"])
    cross = 2 * product(left.T @ stats["xd"], G @ right.T)
    gram = right @ G @ right.T
    loss = product(left.T @ stats["xx"] @ left, gram)
    slope_penalty = lam * product(left.T @ left, gram)
    raw = target + intercept_penalty + loss - cross
    total = raw + slope_penalty
    return dict(
        baseline=float(target),
        intercept_penalty=float(intercept_penalty),
        slope_penalty=float(slope_penalty),
        data_loss=float(raw),
        objective=float(total),
        reduction=float(target - total),
        fraction=float((target - total) / target),
    )


def solve(stats, arm, r):
    start = perf_counter()
    X = stats["xx"]
    if arm not in ("odds", "state") or X.dtype != torch.float64 or not 1 <= r < len(X):
        raise ValueError("Expected double-precision sufficient statistics")
    identity = torch.eye(len(X), device=X.device, dtype=X.dtype)
    x, d = stats["mean"].chunk(2)
    G = stats["odds"] if arm == "odds" else identity
    lam = X.diagonal().mean().item() * 0.01
    if lam <= 0:
        raise ValueError("No student variation")
    A = X + lam * identity
    L = torch.linalg.cholesky(A)
    R = torch.linalg.cholesky(G) if arm == "odds" else identity
    M = below(L, stats["xd"]) @ R
    # M Q = P Σ. Only r columns are needed on the left.
    C = sym(M.T @ M)
    start_eig = perf_counter()
    evals, V = torch.linalg.eigh(C)
    eig = perf_counter() - start_eig
    vals = evals.flip(0)
    if vals[0] <= 0 or vals[-1] < -1e-9 * vals[0] or vals[r - 1] <= 0:
        raise ArithmeticError("Invalid rank or eigenvalues")
    Q = V[:, -r:].flip(1)
    scale = vals[:r].sqrt().sqrt()
    P = (M @ Q) / scale.square()[None, :]
    U = above(L, P * scale[None, :])
    T = above(R, Q * scale[None, :]).T
    b = d - (x @ U) @ T
    raw = dict(left=U, right=T, bias=b)
    fitted = {k: v.float().contiguous().cpu() for k, v in raw.items()}
    peak = vals[:r].sum().item()
    ideal = evaluate(stats, G, raw, lam)
    delivered = evaluate(stats, G, {k: v.to(X.device) for k, v in fitted.items()}, lam)
    # Check the diagonal cross moment on the retained subspace and check
    # every feature of the whitened Gram matrix before rotation.
    right_basis = R @ Q
    left_basis = above(L, P)
    kept = identity[:r, :r]
    checks = dict(
        centered_x=deviation(L @ L.T, A),
        output=deviation(R @ R.T, G),
        whitened=deviation(below(L, below(L, A).T), identity),
        p_gram=deviation(left_basis.T @ A @ left_basis, kept),
        q_gram=deviation(Q.T @ Q, kept),
        selected_cross=deviation(
            left_basis.T @ stats["xd"] @ right_basis, torch.diag(scale.square())
        ),
        eigen=deviation(C @ Q, Q * vals[:r]),
        trace=abs(float(vals.sum() - M.square().sum())) / (1 + float(vals.sum())),
        optimality=abs(peak - ideal["reduction"]) / (1 + abs(peak)),
        stored=abs(peak - delivered["reduction"]) / (1 + abs(peak)),
    )
    if any(not 0 <= v <= 1e-7 for v in checks.values()) or ideal["data_loss"] < -1e-8:
        raise ArithmeticError(str(checks))
    return fitted, dict(
        rank=r,
        inputs=len(X),
        slope_ridge=lam,
        metric=arm,
        actual=delivered,
        unrounded=ideal,
        energy_optimum=peak,
        total_nonconstant_energy=float(vals.sum()),
        eigenvalues=vals[: r + 2].tolist(),
        squared_gap=float(vals[r - 1] - vals[r]),
        smallest=float(vals[-1]),
        checks=checks,
        parameters=sum(t.numel() for t in fitted.values()),
        eigh_s=eig,
        elapsed_s=perf_counter() - start,
    )
