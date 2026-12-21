"""Pre-training compatibility test using original stored training units."""

import sys

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from research.visual_phrases import prepare as data, learning as base
from research.question_change import paths as d, align
from equisymbol import run_prior as rp
from . import study as s
from .study import c


def manual(source, ids):
    def affine(y, name):
        return F.linear(y, source[name + ".weight"], source[name + ".bias"])

    def norm(y, name):
        return F.layer_norm(
            y, (rp.D,), source[name + ".weight"], source[name + ".bias"], 1e-5
        )

    tok = "roberta.embeddings."
    b, n = ids.shape
    assert n <= 512
    rows = source[tok + "word_embeddings.weight"][ids]
    location = torch.arange(n)[None, :] + 2
    x = norm(
        rows
        + source[tok + "token_type_embeddings.weight"][0]
        + source[tok + "position_embeddings.weight"][location],
        tok + "LayerNorm",
    )
    outcome = []
    for block in range(24):
        name = f"roberta.encoder.layer.{block}."
        q, k, v = (
            affine(x, name + "attention.self." + a)
            .reshape(b, n, 16, 64)
            .transpose(1, 2)
            for a in ("query", "key", "value")
        )
        attention = (
            ((q @ k.transpose(-2, -1)) / 8.0)
            .masked_fill((ids == 1)[:, None, None, :], -torch.inf)
            .softmax(-1)
        )
        z = (attention @ v).transpose(1, 2).reshape(b, n, 1024)
        x = norm(
            x + affine(z, name + "attention.output.dense"),
            name + "attention.output.LayerNorm",
        )
        x = norm(
            x
            + affine(
                F.gelu(affine(x, name + "intermediate.dense")), name + "output.dense"
            ),
            name + "output.LayerNorm",
        )
        if block + 1 in (12, 18, 24):
            outcome.append(x)
    return (*outcome, affine(x, "qa_outputs"))


def words(geo):
    ids = np.load(s.STOCK / "embedding.npy", allow_pickle=False)
    row = rp.visual_rows(ids)
    where = d.assets()
    assert d.REVISION == rp.RELEASE and rp.require(
        where / "model.safetensors", rp.WEIGHTS
    ).samefile(rp.DEFAULT)
    vocab = align.pieces()
    bank = c.read(s.STOCK / "lexicon.json")
    cohort = d.read(d.POPULATION, geo["bindings"]["population"])
    labels, hashes = data.roster(cohort)
    assert bank["hashes"] == hashes and bank["keys"][:4] == [[]] * 4
    assert len(bank["keys"]) == rp.V
    for j, i in enumerate(ids.tolist()[4:], 4):
        printed = vocab.id_to_piece(i - 1).replace("▁", " ")
        assert [labels[ch] for ch in printed] == bank["keys"][j]
        assert abs(bank["scores"][j] - vocab.get_score(i - 1)) < 1e-7
    return row


@torch.inference_mode()
def main(plan, method):
    t = s.start("transfer", True)
    if (
        plan != s.PINS[str(s.A / "protocol.md")]
        or method != s.PINS[str(s.A / "method.md")]
    ):
        raise ValueError("Experiment changed")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    b = s.bind(s.R / "transfer.py", "research/question_change/align.py")
    inventory = data.verify(s.COURSE)
    assert inventory["private"]["embedding.npy"] == rp.ASSIGNMENT
    d.read(data.PUBLIC / "initial.json", s.INITIAL)
    geo, index, _, pairs = d.raw()
    ids = words(geo)
    lengths = np.load(s.STOCK / "lengths.npy", allow_pickle=False)
    plan = base.schedule(index, pairs, lengths, 0)
    order = base.signature(plan)
    counts = sum(len(z.ids) for z in plan)
    assert counts == d.COUNT and sum(z.pairs for z in plan) == d.PAIRS
    assert (np.sort(np.concatenate([z.ids for z in plan])) == np.arange(counts)).all()
    model = rp.Prior.load(s.STOCK / "embedding.npy")
    store = load_file(str(rp.DEFAULT))
    raw = store["roberta.embeddings.word_embeddings.weight"]
    for ix in range(0, rp.V, 512):
        assert torch.equal(
            raw.index_select(0, ids[ix : ix + 512]), model.book.weight[ix : ix + 512]
        )
    ledger = np.memmap(
        s.STOCK / "words.bin", mode="r", dtype="<i2", shape=(len(index), 966)
    )
    pick = int(np.nonzero(lengths <= 500)[0][0])
    n = int(lengths[pick])
    short = torch.from_numpy(ledger[pick : pick + 1, : n + 7].astype(np.int64))
    assert (short[:, n:] == 1).all() and not (short[:, :n] == 1).any()
    rev = ids[short]
    a = model(short)
    z = manual(store, rev)
    gaps = [
        float((u - v).abs().max()) for u, v in zip((*a.state, a.raw), z, strict=True)
    ]
    print("float32 discrepancies", gaps, flush=True)
    # Allow differences from fused attention. Compare all coordinates.
    assert max(gaps) < 0.003 and torch.equal(
        a.raw[:, :n].argmax(1), z[-1][:, :n].argmax(1)
    )

    long = int(lengths.argmax())
    seq = torch.from_numpy(ledger[long : long + 1, : lengths[long]].astype(np.int64))
    work = model(seq)
    assert int(lengths[long]) == 888 and all(
        z.isfinite().all() for z in (*work.state, work.raw)
    )
    s.save(
        "transfer",
        t,
        b,
        source=d.MODEL,
        revision=d.REVISION,
        source_weights=rp.WEIGHTS,
        assignment=rp.ASSIGNMENT,
        original_trained=sum(z.numel() for z in store.values()),
        projected=sum(z.numel() for z in model.parameters()),
        rows=len(ids),
        exact_rows=len(ids),
        checked_token_ids=len(ids) - 4,
        taps=rp.TAPS,
        errors=gaps,
        length=n,
        ordinal=pick,
        complete=True,
        padded=7,
        long=int(lengths[long]),
        steps=len(plan),
        order=order,
        runs=int(lengths.sum()),
        samples=counts,
        pairs=d.PAIRS,
        maximum_batch=max(len(z.ids) for z in plan),
        maximum_tokens=max(z.tokens * len(z.ids) for z in plan),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
