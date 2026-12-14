"""Apply a continued three-digit reader to the original single-character observations."""

from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import torch
from safetensors.torch import load_file

from radial.stream_scalar import modes
from radial.stream_selection_base import lexicon
from research import train_stream_scalar_cuts as fit
from research import choose_stream_reading_layer as old
from research import score_stream_expansion as direct
from research.measure_stream_scalar import OLD, SLOTS, records, HERE as PREVIOUS
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.stream_legend import sha, write

HERE = "research/measure_stream_scalar_cuts.py"
OUT = fit.PUBLIC / "development.json"
REPLIES = fit.LOCAL / "development"


@torch.inference_mode()
def predict(dev):
    net = fit.restore(dev)
    exp = direct.fit.Batches(dev, fit=False)
    bank = load_file(str(fit.base.FEATURES_DIR / "dev.safetensors"), device=str(dev))
    matrix = torch.zeros(fit.N + 1, 384, device=dev)
    seen = torch.zeros(len(matrix), dtype=torch.bool, device=dev)
    matrix[bank["indices"]] = bank["measurements"].float()
    seen[bank["indices"]] = True
    n = len(exp.corpus)
    out = torch.full((n, 3), 255, dtype=torch.uint8, device=dev)
    probability = torch.zeros(n, dtype=torch.float32, device=dev)
    visible = torch.zeros(n, dtype=torch.bool, device=dev)
    t = perf_counter()
    for w, batch in exp.plan:
        labels, mask = exp.read(w, batch)
        address = exp.locations(w, batch)[mask]
        key = torch.where(labels < 0, fit.N, labels)
        top, score = modes(net(matrix[key], mask))
        out[address] = top[mask].byte()
        probability[address] = score[mask]
        visible[address] = seen[key[mask]]
    assert (out != 255).all() and torch.isfinite(probability).all() and probability.max() <= 0
    return out.cpu().numpy(), probability.cpu().numpy(), visible.cpu().numpy(), perf_counter() - t


def main(pin):
    t = perf_counter()
    if not __debug__ or OUT.exists() or REPLIES.exists():
        raise ValueError("Use first comparison only")
    x = fit.verify(pin)
    direct.fit.verify_schedule()
    control = old.authenticate(OLD)
    y = direct.verify(SLOTS)
    assert control["decision"]["preference"] == "field" and y["decision"]["choice"] == "tied"
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    with job(0.80) as run, TemporaryDirectory(dir=fit.LOCAL) as d:
        if run.world != 1 or "4090" not in torch.cuda.get_device_name():
            raise RuntimeError("Use one 4090")
        output = Path(d)
        top, lp, seen, elapsed = predict(run.device)
        top.tofile(output / "digits.u8")
        lp.tofile(output / "logp.f32")
        seen.tofile(output / "visible.bool")
        print("pre-reference", sha(output / "digits.u8"), elapsed, flush=True)
        assert np.array_equal(seen, np.fromfile(direct.OUTPUT / "visible.bool", dtype=bool))
        with np.load(old.COSTS, allow_pickle=False) as archive:
            previous = archive["field_pred"]
        typed = np.fromfile(fit.FILES / "dev.u16", dtype="<u2")
        rows = np.load(fit.FILES / "dev.npy", allow_pickle=False)
        ids = np.fromfile(direct.TABLE / "dev.u16", dtype="<u2").reshape(-1, 4)
        prior = np.fromfile(direct.OUTPUT / "tied.u16", dtype="<u2").reshape(-1, 4)
        codec, _ = lexicon()
        groups, shifts, totals = records(
            rows, typed, typed != old.UNK, seen, previous, ids, top, prior, codec
        )
        assert totals["tied"]["edit"] == y["metrics"]["tied"]["pieces"]["edit"]
        assert groups["all"]["field"]["exact"] == control["scores"]["field"]["correct"]
        n = groups["covered"]["scalar"]
        size = x["parameters"]["total"] + x["parameters"]["camera"]
        decision = dict(accuracy=n["exact"] * 100 >= 99 * n["n"], size=size < 6738948)
        assert fit.verify(pin) == x
        cost = resources(t)
        assert (
            cost["allocated"] < 21 * 2**30
            and cost["wall_seconds"] < 5400
            and cost["cgroup_peak"] < 20 * 2**30
            and not cost["swap"]
        )
        files = {p.name: sha(p) for p in sorted(output.iterdir())}
        output.rename(REPLIES)
        write(
            OUT,
            dict(
                script=sha(HERE),
                control_script=sha(PREVIOUS),
                fit=pin,
                old=OLD,
                direct=SLOTS,
                seconds=elapsed,
                cost=cost,
                groups=groups,
                changes=shifts,
                pieces=totals,
                files=files,
                decision=decision,
                parameters=size,
            ),
        )
        print(sha(OUT), n, shifts, decision, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
