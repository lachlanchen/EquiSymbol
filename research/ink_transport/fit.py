"""Produce the two affine maps from the same moments and compare the optima."""

import sys

from safetensors.torch import save, load_file
import torch

from research.ink_prediction import study as old
from research.visual_dialogue import common as c, learn
from equisymbol.visual_dialogue.ink_transport import RANK, SIZE, Transport
from . import solve, study as s


def valid(path, weight):
    if weight["parameters"] != SIZE:
        raise ArithmeticError("Wrong compression")
    transform = Transport.read(path, weight["file"], "cpu")
    if learn.digest(transform.state_dict()) != weight["digest"]:
        raise ArithmeticError("Change on disk")
    return transform


def main(source, full_fit):
    start = s.begin("fit")
    if torch.get_num_threads() != 1 or any(s.trained(arm).exists() for arm in s.FITS):
        raise RuntimeError("One fresh one-core solver required")
    report = s.read("statistics", source)
    previous = old.read("fit-ink", full_fit)
    if previous["order"] != report["order"] or previous["prefix"] != report["prefix"]:
        raise ValueError("Other training course")
    bindings = report["bindings"] | s.bind(
        s.path("statistics"), old.path("fit-ink"), s.R / "solve.py", s.R / "fit.py"
    )
    arrays = load_file(c.check(s.PRIVATE, report["file"]))
    if (
        learn.digest(arrays) != report["digest"]
        or int(arrays["counts"].sum()) != 589192
    ):
        raise ValueError("Damaged statistics")
    models = {}
    summaries = {}
    values = {}
    for arm in s.FITS:
        params, result = solve.solve(arrays, arm, RANK)
        models[arm] = params
        summaries[arm] = result
        values[arm] = {}
        for metric in s.FITS:
            gram = (
                arrays["odds"]
                if metric == "odds"
                else torch.eye(len(arrays["xx"]), dtype=torch.float64)
            )
            values[arm][metric] = solve.evaluate(
                arrays, gram, params, result["slope_ridge"]
            )
        print(arm, result["elapsed_s"], result["actual"], flush=True)
    for arm, other in zip(s.FITS, reversed(s.FITS), strict=True):
        base = values[arm][arm]
        if abs(
            base["objective"] - summaries[arm]["actual"]["objective"]
        ) > 1e-7 or base["objective"] > values[other][arm]["objective"] + 1e-7 * (
            1 + base["baseline"]
        ):
            raise ArithmeticError(
                "Cross-metric ordering disagrees with rank certificate"
            )
    for arm, params in models.items():
        p = s.trained(arm)
        payload = save(params)
        pin = c.install(p, lambda f: f.write(payload))
        summaries[arm].update(file=pin, bytes=len(payload), digest=learn.digest(params))
        valid(p, summaries[arm])
    if summaries["odds"]["digest"] == summaries["state"]["digest"]:
        raise ArithmeticError("Indistinguishable fits")
    s.publish(
        "fit",
        start,
        bindings,
        statistics=source,
        full_fit=full_fit,
        models=summaries,
        objectives=values,
        compression=previous["trainable"] / SIZE,
        earlier_parameters=previous["trainable"],
        earlier_bytes=previous["bytes"],
        original_parameters=report["gpu"]["parameters"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
