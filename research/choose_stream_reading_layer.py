"""Choose an image-only spelling adapter from matched terminal states on development."""

from collections import defaultdict
from hashlib import sha256
import sys
from time import perf_counter

import torch
import numpy as np
from safetensors.torch import load_file

from radial.stream_reading_layer import Layer, CENTRAL, MEASURE, NAMES, MODES
from research.observe_stream_reading_layer import verify, FEATURES_DIR, DEV
from research.paint_stream_reading_layer import FOLDER
from research.prepare_stream_reading_layer import LOCAL, PUBLIC, FILES, UNK
from research.stream_reading_batches import N, Sequence
from research.train_stream_reading_layer import check, paths
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.stream_legend import read, write, sha

DOC = PUBLIC / "choice.json"
COSTS = LOCAL / "development.npz"
HERE = "research/choose_stream_reading_layer.py"


def signatures():
    return {
        p: sha(p)
        for p in (
            HERE,
            "research/train_stream_reading_layer.py",
            "research/stream_reading_batches.py",
            "research/observe_stream_reading_layer.py",
            "radial/stream_reading_layer.py",
        )
    }


def authenticate(selected):
    if not __debug__ or sha(DOC) != selected:
        raise ValueError("Invalid release")
    result = read(DOC)
    assert result["bindings"] == signatures() and sha(COSTS) == result["archive"]
    match(result["observations"], result["fits"])
    return result


def match(obs, pins):
    record = verify(obs)
    runs = {arm: check(arm, pins[arm], obs) for arm in MODES}
    assert all(x["draws"] == runs["dense"]["draws"] for x in runs.values())
    return record


def select(metrics):
    votes = {k: v["correct"] for k, v in metrics.items()}
    total = metrics["dense"]["total"]
    assert total > 0 and all(x["total"] == total for x in metrics.values())
    # Inclusive boundary is 1/400 of all positions. An exact tie favours independence.
    prefer = "field" if (votes["dense"] - votes["field"]) * 400 <= total else "dense"
    if votes["mentor"] > votes["field"] and (votes["dense"] - votes["mentor"]) * 400 <= total:
        prefer = "mentor"
    return dict(
        preference=prefer,
        exceeds_eye=votes[prefer] > votes["reference"],
        any_improvement=max(votes[k] for k in MODES) > votes["reference"],
    )


def alias_groups():
    with np.load(FOLDER / (DEV[0] + ".npz"), allow_pickle=False) as obj:
        ids = obj["indices"]
        physical = obj["pixels"]
    grouped = defaultdict(list)
    for i, z in zip(ids, physical, strict=True):
        grouped[sha256(z.tobytes()).digest()].append(int(i))
    labels = np.zeros(65536, bool)
    for members in grouped.values():
        if len(members) > 1:
            labels[members] = True
    return labels


def counts(answer, confidence, bits, gold, starts, letters, alias):
    visible = answer != UNK
    correct = gold == answer
    assert not np.any(visible & (gold == UNK))
    correct &= visible
    assert np.isfinite(bits[visible]).all() and np.all(bits[visible] >= 0)
    assert np.isfinite(confidence[visible]).all() and np.all(
        (confidence[visible] >= 0) & (confidence[visible] <= 1)
    )
    all_good = ~np.logical_or.reduceat(~correct, starts)
    readable = ~np.logical_or.reduceat(~visible, starts)

    def subset(mask):
        return dict(total=int(mask.sum()), correct=int(correct[mask].sum()))

    shifts = alias[gold]
    space = gold == letters.index(" ")
    latin = (gold > letters.index(" ")) & (gold <= letters.index("~"))
    eligible = visible & shifts
    buckets = []
    for h in range(10):
        take = visible & (confidence >= h / 10) & ((confidence < (h + 1) / 10) if h < 9 else True)
        buckets.append({**subset(take), "confidence": float(confidence[take].sum(dtype=np.float64))})
    return dict(
        total=len(gold),
        correct=int(correct.sum()),
        readable=int(visible.sum()),
        complete=int(all_good.sum()),
        pieces=len(all_good),
        covered=int(readable.sum()),
        bits=float(bits[visible].mean(dtype=np.float64)),
        collision=subset(eligible),
        other=subset(visible & ~shifts),
        space=subset(space),
        ascii_nonspace=subset(latin),
        nonspace=subset(visible & ~space),
        confidence=buckets,
    )


def restore(mode, device):
    if mode == "reference":
        return None
    model = Layer(N, mode)
    model.load_state_dict(load_file(str(paths(mode)[1])), strict=True)
    return model.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def evaluate(seq, model, table, eye):
    start = perf_counter()
    dev = seq.device
    ids = table["indices"]
    matrix = torch.zeros((N + 1, table["measurements"].shape[1]), device=dev)
    matrix[ids] = table["measurements"].float()
    seen = torch.zeros(N + 1, device=dev, dtype=torch.bool)
    seen[ids] = True
    n = len(seq.corpus)
    choice = torch.full((n,), -2, dtype=torch.int32, device=dev)
    certainty = torch.full((n,), -1.0, device=dev)
    bits = torch.full((n,), -1.0, device=dev)
    for w, batch in seq.plan:
        labels, keep = seq.read(w, batch)
        key = torch.where(labels < 0, N, labels)
        visible = seen[key]
        x = matrix[key]
        if model is None:
            logits = (x[..., :CENTRAL] * MEASURE) @ eye.T
        else:
            logits = model(x, eye, keep)
        loc = seq.location.index_select(0, torch.as_tensor(batch, device=dev))[:, 0, None]
        slot = (loc + torch.arange(w, device=dev)[None, :])[keep]
        a = visible[keep]
        # Compute in float32 for both the prior and the learned head.
        best, ids = logits.max(-1)
        y = logits.gather(-1, labels.clamp_min(0).unsqueeze(2)).squeeze(-1)
        norm = torch.logsumexp(logits, -1)
        choice[slot] = torch.where(a, ids[keep], UNK).int()
        certainty[slot] = torch.where(a, (best - norm).exp()[keep], -1.0)
        bits[slot] = torch.where(a, ((norm - y) / np.log(2))[keep], -1.0)
        del logits
    assert not torch.any(choice < 0)
    out = choice.cpu().numpy().astype("<u2"), certainty.cpu().numpy(), bits.cpu().numpy()
    return out, perf_counter() - start


def main(obs, *pins):
    start = perf_counter()
    if DOC.exists() or COSTS.exists():
        raise FileExistsError("Development selection exists")
    fits = dict(zip(MODES, pins, strict=True))
    verified = match(obs, fits)
    before = signatures()
    alias = alias_groups()
    store = {}
    results = {}
    wall = {}
    letters = (FILES / "alphabet.txt").read_text()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    with job(0.78) as run:
        if run.world != 1 or "4090" not in torch.cuda.get_device_name():
            raise RuntimeError("Use one 4090")
        dev = run.device
        eye = load_file(str(FEATURES_DIR / "reference.safetensors"), device=str(dev))["keys"].float()
        table = load_file(str(FEATURES_DIR / "dev.safetensors"), device=str(dev))
        seq = Sequence(dev, False, budget=3072)
        gold = seq.corpus.cpu().numpy()
        pos = seq.rows["offset"].astype("i8")
        for mode in NAMES:
            model = restore(mode, dev)
            values, seconds = evaluate(seq, model, table, eye)
            for label, arr in zip(("pred", "confidence", "bits"), values, strict=True):
                store[mode + "_" + label] = arr
            wall[mode] = seconds
            r = counts(*values, gold, pos, letters, alias)
            results[mode] = r
            print(
                "dev",
                mode,
                r["correct"],
                r["total"],
                r["complete"],
                r["collision"],
                round(r["bits"], 6),
                round(seconds, 3),
                flush=True,
            )
            del model
        with COSTS.with_suffix(".tmp").open("wb") as f:
            np.savez(f, **store)
        assert match(obs, fits) == verified and before == signatures()
        decision = select(results)
        cost = resources(start)
        assert (
            cost["allocated"] <= 21 * 2**30
            and cost["wall_seconds"] < 10800
            and not cost["swap"]
            and cost["cgroup_peak"] <= 20 * 2**30
        )
        COSTS.with_suffix(".tmp").rename(COSTS)
        record = dict(
            bindings=before,
            observations=obs,
            fits=fits,
            archive=sha(COSTS),
            scores=results,
            decision=decision,
            seconds=wall,
            cost=cost,
        )
        write(DOC, record)
        print(sha(DOC), decision, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
