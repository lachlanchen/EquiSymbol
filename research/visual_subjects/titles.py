"""Predict blind addresses, then recover labels after verifying both endpoint files."""

from time import perf_counter
import sys

import numpy as np
import torch

from equisymbol.learned_query import addresses
from .train import t, transfer, PUBLIC, PRIVATE, MODEL, Subject, signed, write, sha
from research.asking_with_ink.assess import limits

SOURCE = "research/visual_subjects/titles.py"
RAW = PRIVATE / "answers.npz"
FREEZE = PUBLIC / "intervals.json"
RESULT = PUBLIC / "titles.json"
PRIOR = "08b72450e078d006ed62cd6b223b35a166630a38694b95be349664666a6358b2"


@torch.inference_mode()
def predict(bank, head):
    out = torch.empty((len(bank.ids), 2), dtype=torch.long, device=bank.ids.device)
    for width, i, j in bank.offsets:
        data, target = bank.batch(width, i, j)
        assert target is None
        out[bank.ids[i:j]] = torch.stack(addresses(head(*data)), 1)
    return out.cpu().numpy().astype("<i4")


def emit(pin):
    start = perf_counter()
    t.cuda()
    report = signed(pin)
    assert not RAW.exists() and not FREEZE.exists()
    cohort = transfer.corpus()
    f = t.require(transfer.FREEZE, PRIOR)
    assert f["source"] == transfer.file()[1] and f["files"][transfer.RAW.name] == sha(transfer.RAW)
    with t.job(0.78) as owner, torch.inference_mode():
        assert owner.world == 1
        before = t.energy(owner.gpus)
        model = t.reader(report["bindings"]["reader"], owner.device)
        bank, auth = t.physical(model, t.source()[1])
        assert auth == report["bindings"]["marks"] == f["bank"]
        pack = t.Bank(cohort, model, bank, None)
        assert pack.info == f["order"]
        head = Subject.load(model, MODEL, report["weights"]).head
        torch.cuda.synchronize()
        tick = perf_counter()
        predicted = predict(pack, head)
        torch.cuda.synchronize()
        elapsed = perf_counter() - tick
        transfer.validate(predicted, cohort.rows)
        # The old address file contains endpoint predictions, never the
        # target set. It is joined only after the new array has been filled.
        with np.load(transfer.RAW, allow_pickle=False) as z:
            old = z["query"].copy()
        transfer.validate(old, cohort.rows)
        after = t.energy(owner.gpus)
        PRIVATE.mkdir(exist_ok=True, parents=True)
        np.savez(RAW, subject=predicted, prompt=old)
        write(
            FREEZE,
            dict(
                source=f["source"],
                fit=pin,
                code=sha(SOURCE),
                prior=PRIOR,
                files={RAW.name: sha(RAW)},
                modes=["subject", "prompt"],
                bank=auth,
                order=pack.info,
                seconds=elapsed,
                before=before,
                after=after,
                cost=t.admission(start),
            ),
        )
        print("terminal", sha(FREEZE), flush=True)


def grade(pin):
    start = perf_counter()
    root = t.bounds(8, False)
    assert not RESULT.exists()
    snapshot = t.require(FREEZE, pin)
    assert snapshot["source"] == transfer.file()[1] and snapshot["prior"] == PRIOR
    assert sha(RAW) == snapshot["files"][RAW.name] and sha(SOURCE) == snapshot["code"]
    assert snapshot["bank"] == signed(snapshot["fit"])["bindings"]["marks"]
    with np.load(RAW, allow_pickle=False) as z:
        assert z.files == snapshot["modes"]
        predictions = dict(query=z["subject"], zero=z["prompt"])
    scores, passed = transfer.joined(transfer.corpus(True), predictions)
    for row in scores.values():
        row["subject"] = row.pop("query")
        row["prompt"] = row.pop("zero")
    assert scores["all"]["prompt"] == 38650
    write(
        RESULT,
        dict(
            answers=pin,
            source=snapshot["source"],
            fit=snapshot["fit"],
            exact=scores,
            development_pass=passed,
            cost=limits(root, start),
        ),
    )
    print(scores, passed, flush=True)
    print("terminal", sha(RESULT), flush=True)


if __name__ == "__main__":
    {"emit": emit, "grade": grade}[sys.argv[1]](*sys.argv[2:])
