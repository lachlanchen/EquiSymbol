"""Original physical positions and paired sequence costs for the gallery-free scalar readout."""

from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import torch
from safetensors.torch import load_file
from rapidfuzz.distance import Levenshtein

from radial.stream_scalar import modes
from radial.stream_selection_base import lexicon
from research import train_stream_scalar as fit
from research import choose_stream_reading_layer as old
from research import score_stream_expansion as direct
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.stream_legend import sha, write

HERE = "research/measure_stream_scalar.py"
OLD = "da9bf0b51f2557ea292a766410b8b89a0c1e1efbc8811932072ee6b6a23c3d83"
SLOTS = "98a8610970c14f524eee185ad878089606640f45f643d7419a31011d3780485c"
OUT = fit.PUBLIC / "development.json"
REPLIES = fit.LOCAL / "development"
SEED = 112734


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


def recover(codec, tape):
    return b"".join(codec.vocabulary[int(i) - 1] for i in tape if i)


def count(target, match):
    return dict(n=int(target.sum()), exact=int((match & target).sum()))


def records(rows, typed, known, seen, old_pred, ids, top, prior, codec):
    alphabet = (fit.FILES / "alphabet.txt").read_text()
    assert len(alphabet) == fit.N
    oldmap = np.full(65536, 0xFFFD, np.uint32)
    oldmap[: len(alphabet)] = list(map(ord, alphabet))
    prior_code = oldmap[old_pred]
    assert np.array_equal(old_pred != old.UNK, seen)
    earlier = (old_pred == typed) & seen
    cumulative = {m: Counter() for m in ("field", "tied", "scalar")}
    keys = np.asarray(top, dtype=np.uint32)
    inc = (keys[:, 0] * 96 + keys[:, 1]) * 64 + keys[:, 2]
    chars = inc + (inc >= 0xD800).astype(np.uint32) * 2048
    fit_mask = np.zeros(0x110000, bool)
    fit_mask[oldmap[: fit.N]] = True
    readback = np.empty(len(typed), np.uint32)
    for i, n in zip(rows["offset"].tolist(), rows["n"].tolist(), strict=True):
        span = slice(i, i + n)
        gold = ids[span].reshape(-1)
        target = gold[gold > 0].tolist()
        original = recover(codec, target)
        ref = original.decode()
        assert len(ref) == n
        readback[span] = list(map(ord, ref))
        projected = prior[span].reshape(-1)
        for name, reading in (("field", prior_code[span]), ("scalar", chars[span]), ("tied", None)):
            if name == "tied":
                terms = projected[projected > 0].tolist()
                body = recover(codec, terms)
            else:
                text = reading.astype("<u4", copy=False).tobytes().decode("utf-32le")
                terms = [x + 1 for x in codec.encode(text)]
                body = text.encode()
            cumulative[name].update(
                pieces=1,
                visible=int(seen[span].all()),
                addresses=len(target),
                bytes=len(original),
                reference_cells=n,
                tokens=len(terms),
                editable=int(body != original),
                equal=int(body == original),
                equal_visible=int(body == original and seen[span].all()),
                same_tokens=int(terms == target),
                edit=Levenshtein.distance(terms, target),
                byte_edit=Levenshtein.distance(body, original),
            )
    assert (readback[known] == oldmap[typed[known]]).all()
    assert not fit_mask[readback[~known]].any()
    correct = chars == readback
    strata = {
        "all": np.ones(len(typed), bool),
        "covered": known,
        "visible": seen,
        "missing": ~known,
        "unpainted": known & ~seen,
        "ascii": readback < 128,
        "han": (readback >= 0x4E00) & (readback <= 0x9FFF),
        "supplementary": readback > 65535,
        "predicted_unlisted": ~fit_mask[chars],
    }
    groups = {k: dict(scalar=count(t, correct), field=count(t, earlier)) for k, t in strata.items()}
    groups["all_strict"] = dict(
        scalar=count(strata["all"], correct & seen), field=count(strata["all"], earlier)
    )
    alias = old.alias_groups()[typed] & seen
    groups["alias"] = dict(scalar=count(alias, correct), field=count(alias, earlier))
    shifts = dict(
        gain=int((correct & ~earlier & known).sum()), loss=int((earlier & ~correct & known).sum())
    )
    return groups, shifts, {k: dict(c) for k, c in cumulative.items()}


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
            and cost["wall_seconds"] < 10800
            and cost["cgroup_peak"] < 20 * 2**30
            and not cost["swap"]
        )
        files = {p.name: sha(p) for p in sorted(output.iterdir())}
        output.rename(REPLIES)
        write(
            OUT,
            dict(
                script=sha(HERE),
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
