"""Check the trained interval law on the first eight questions of each training corpus."""

from __future__ import annotations

from time import perf_counter
import sys

import numpy as np
import torch

from radial import stream_passage_pointer as reader
from radial.stream_image_pointer import marginal
from research import train_stream_image_pointer as fit
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

loader = fit.loader
data = fit.lens.data
HERE = "research/replay_stream_pointer_law.py"
OUT = data.OUT / "training-replay.json"


def checked(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Check the fit and interval law first")
    r = read(OUT)
    assert r["script"] == sha(HERE) and r["reader"] == sha("radial/stream_passage_pointer.py")
    return {arm: fit.checked(arm, r["fits"][arm]) for arm in fit.NAMES}


def direct(values, prior, n, p, gold):
    """First sum over all endpoints in FP64. No band multiplication or gather."""
    start, end, left, right = values[0, n : n + p].double().split([1, 1, 32, 32], dim=-1)
    dots = left @ right.T / np.sqrt(32.0)
    i = np.arange(p)
    length = i[None, :] - i[:, None]
    legal = (length >= 0) & (length < 96)
    a, b = np.where(legal)
    ids = a * 96 + length[legal]
    val = (dots + start + end.T).numpy()[legal] + prior.double().numpy()[length[legal]]
    prob = np.exp(val - val.max())
    prob /= prob.sum()
    correct = np.isin(ids, gold)
    assert np.count_nonzero(correct) == len(gold)
    return ids, val, prob, -np.log(prob[correct].sum())


def one(model, bank, page, sizes, gold):
    captures = []
    hook = model.edges.register_forward_hook(lambda _, args, value: captures.append(value))
    try:
        logits = model(page, bank)
    finally:
        hook.remove()
    n, p = sizes
    ids, dense, pb, reference = direct(captures[0], model.length, n, p, gold)
    actual = logits[0].numpy()
    valid = np.flatnonzero(np.isfinite(actual))
    np.testing.assert_array_equal(valid, ids + n * 96)
    vec = actual[valid]
    gap = np.max(np.abs(vec - dense))
    posterior = logits[0].softmax(0).numpy()[valid]
    grad = marginal(logits, torch.tensor([gold.tolist()]) + n * 96).item()
    answer, mass, next_mass = reader.decisions(logits, page)[0]
    assert ids[np.argmax(vec)] == answer and np.isclose(mass, max(posterior), rtol=1e-5)
    assert gap < 5e-5 and abs(grad - reference) < 5e-5 and max(np.abs(posterior - pb)) < 2e-5
    delta = float(dense.max() - dense[np.argmax(vec)])
    assert delta <= 2 * gap + 1.0e-11
    return dict(
        addresses=len(ids),
        score_error=float(gap),
        nll_error=abs(float(reference) - grad),
        probability_error=float(np.max(abs(posterior - pb))),
        argmax_changed=bool(delta),
        original_tied=bool(np.sum(vec == max(vec)) > 1),
        mass=mass,
        exact=bool(answer in gold),
        best=answer,
        second=next_mass,
    )


@torch.inference_mode()
def replay(arm, pin):
    layer = reader.restore(arm, pin, "cpu")
    bank, letters, names = fit.lens.load()
    bank = torch.from_numpy(bank)
    width = layer.width
    layout = np.memmap(loader.struct.FILE, "u1", "r").reshape(-1, 48)
    rows, keys = data.rows()
    truth = np.fromfile(data.DIR / "positions", "<u4")
    weights = None
    if width:
        weights = np.memmap(loader.heads.files(arm)[0], "u1", "r").reshape(-1, width)
    details = []
    for t in (0, 1):
        for i in np.flatnonzero(rows["task"] == t)[:8]:
            r = rows[i]
            offset, n, p, pos, num = (int(r[k]) for k in ["keys", "question", "page", "start", "count"])
            inds = slice(offset, offset + n + p)
            gold = truth[pos : pos + num].astype(int)
            src = keys[inds]
            left, size = divmod(int(gold[0]), 96)
            visible = src[n:]
            word = visible[left : left + size + 1]
            matches = np.flatnonzero(
                np.all(np.lib.stride_tricks.sliding_window_view(visible, len(word)) == word, axis=-1)
            )
            np.testing.assert_array_equal(gold, matches * 96 + size)
            raw = letters[inds]
            surface = reader.sight.spell(names, raw)
            features = reader.sight.local(src, raw, surface, n)
            np.testing.assert_array_equal(layout[inds], features)
            page = reader.Page(
                torch.tensor(src[None].astype(int)),
                torch.from_numpy(features[None]),
                None if not width else torch.tensor(np.array(weights[inds])[None]),
                torch.tensor([[n, p]]),
            )
            probe = one(layer, bank, page, (n, p), gold)
            details.append(dict(row=int(i), language=t, cells=n + p, **probe))
    return details


def main(*pins):
    t = perf_counter()
    cg = cpu()
    if not __debug__ or OUT.exists():
        raise ValueError("Preserve original audit")
    torch.set_num_threads(1)
    bound = dict(zip(fit.NAMES, pins, strict=True))
    contracts = [fit.checked(a, b) for a, b in bound.items()]
    assert len({v["start"] for v in contracts}) == 1
    assert len({tuple(v["evidence"][:2]) for v in contracts}) == 1
    rows, _ = data.rows()
    agenda = loader.plans(rows)
    for card in contracts:
        for epoch, schedule in zip(card["epochs"], agenda, strict=True):
            assert epoch["order"] == loader.fingerprint(schedule)
            assert epoch["observations"] == [57820, 9622 * 3]
        assert card["sites"] == loader.EPOCHS * int(
            np.sum((rows["question"].astype(int) + rows["page"]) * (1 + 2 * rows["task"]))
        )
    all_rows = {arm: replay(arm, pin) for arm, pin in bound.items()}
    flat = [r for v in all_rows.values() for r in v]
    summary = {
        k: sum(r[k] for r in flat) for k in ("cells", "addresses", "argmax_changed", "original_tied")
    }
    summary.update(
        {k: max(r[k] for r in flat) for k in ("score_error", "probability_error", "nll_error")}
    )
    assert len(flat) == 48
    report = dict(
        fits=bound,
        reader=sha("radial/stream_passage_pointer.py"),
        script=sha(HERE),
        summary=summary,
        checks=all_rows,
        cost=receipt(cg, t),
    )
    write(OUT, report)
    print(sha(OUT), summary, report["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
