"""Observe only the original training questions and validate the aligned features."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from time import perf_counter
import sys

import numpy as np
import torch

from radial import stream_glyph_states as features
from research import measure_stream_pointer as previous
from research.stream_legend import sha, write, read

lens = previous.lens
SOURCE = "a37fc821d55042b9322e52fffe15861cd8700db33d8be01131386d27403c8ecc"
HEADS = "1184406f482275bb137c68479809e709a73f2f930befb8c43c2bd75c56423e80"
RULE = "96e8412f77531bdf85e58bc2f5baf65ffe627ef3b0359686cdad2d418a6c3a04"
PARENT = "5537d5d37ba1ab05daf3426b361ab90fef815591d84a8c2dcc3358f2cfb9daa9"
LOCAL = lens.data.HERE / "states"
PUBLIC = lens.data.OUT / "states"
SCRIPT = "research/observe_stream_glyph_states.py"
BANK = LOCAL / "observations.u8"
OUT = PUBLIC / "observations.json"
WIDTH = features.MID + features.SIGNALS
FILES = (
    SCRIPT,
    "radial/stream_first_symbol.py",
    "radial/stream_glyph_states.py",
    "radial/stream_state_pointer.py",
)


def bind():
    if (
        not __debug__
        or sha(PUBLIC / "design.md") != RULE
        or sha(lens.data.OUT / "fit-native.json") != PARENT
    ):
        raise ValueError("Review the registered control")
    return dict(
        rule=RULE,
        prior=PARENT,
        previous=HEADS,
        source=SOURCE,
        channels=list(features.CHOSEN),
        code={k: sha(k) for k in FILES},
    )


def verified(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Missing measurement receipt")
    x = read(OUT)
    assert x["bindings"] == bind() and x["sha256"] == sha(BANK)
    assert x["positions"] * WIDTH == BANK.stat().st_size and x["counts"]["queries"] == 67442
    return x


def independent(net, alphabet, raw):
    """Use vocabulary order and explicit ownership, independent of both fast reductions."""
    observations = []

    def capture(batch, pairs, dist, states, values):
        assert len(pairs) == 1
        seq = values.double().cpu().numpy()
        scores = dist[0].double().cpu().numpy()
        original = states[0].double().cpu().numpy()
        view = batch[0][1]
        a, b = pairs[0]
        table = {}
        # Strip *one* possible initial space, leaving other whitespace intact.
        for i, word in enumerate(alphabet.words):
            for offset in (0, 1):
                if offset and word[:1] != b" ":
                    continue
                part = word[offset:]
                for k in range(1, min(8, len(part)) + 1):
                    event = (offset, part[:k])
                    if event not in table:
                        table[event] = [0.0, 0.0]
                    if k == len(part):
                        table[event][0] += scores[i]
                    table[event][1] += scores[i]
        expected = []
        words = []
        owner = iter(view.token)
        for text in (a, b):
            for j, g in enumerate(text):
                ptr = [next(owner) for byte in g.encode()]
                words.append(original[ptr].mean(0))
                suffix = text[j : j + 8].encode()
                row = []
                for lead in (0, 1):
                    for k in range(1, 9):
                        row.extend(
                            table.get((lead, suffix[:k]), (0.0, 0.0)) if len(suffix) >= k else (0.0, 0.0)
                        )
                expected.append(row)
        assert next(owner, None) is None
        delta = np.abs(seq[:, -32:] - np.array(expected))
        drift = np.abs(seq[:, 160:-32] - np.array(words))
        assert delta.max() < 1e-6 and drift.max() < 2e-5
        ids = torch.tensor([view.ids], device=dist.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dist.is_cuda):
            alone = net(ids, last=True)[0, 0].float().softmax(-1)
        assert torch.equal(alone, dist[0])
        observations.append(
            dict(
                positions=len(words),
                probabilities=delta.size,
                states=drift.size,
                max_relative_to_unit=float(delta.max()),
                max_state_error=float(drift.max()),
                output_positions=dist.size(1),
            )
        )

    features.evidence(alphabet, net, [raw], budget=1024, verify=True, capture=capture)
    return observations


@torch.inference_mode()
def main(pin):
    t = perf_counter()
    if not pin or pin != RULE or BANK.exists() or OUT.exists():
        raise ValueError("Use a fresh registered bank")
    lens.numerical()
    torch.set_num_threads(1)
    bindings = bind()
    LOCAL.mkdir(parents=True, exist_ok=True)
    lens.validate(SOURCE)
    ref = previous.checked("native", HEADS, SOURCE)
    _, obs, names = lens.load()
    idx, _ = lens.data.rows()
    pos = 0
    prompts = sha256()
    actual = sha256()
    counts = Counter()
    high = 0
    changes = 0
    max_jump = 0

    def notify(i, views):
        nonlocal high
        counts["queries"] += 1
        counts["partitioned"] += int(len(views) > 1)
        prompts.update(len(views).to_bytes(4, "big"))
        for v in views:
            counts["views"] += 1
            counts["tokens"] += len(v.ids)
            high = max(high, len(v.ids))
            prompts.update(np.asarray([v.left, v.right, len(v.ids), *v.ids], dtype="<u4").tobytes())

    with lens.job(0.8) as run:
        e0 = lens.energy(run.gpus)
        alphabet, net, info = previous.restore("native", run.device)
        assert info == ref["model"]
        probes = [
            previous.readings(idx[np.flatnonzero(idx["task"] == i)[:1]], obs, names)[0] for i in (0, 1)
        ]
        checks = [independent(net, alphabet, q) for q in probes]
        print("independent", checks, flush=True)
        t0 = perf_counter()
        with BANK.open("xb") as file, previous.files("native")[0].open("rb") as base:
            for start in range(0, len(idx), 512):
                batch = idx[start : start + 512]
                assert pos == int(batch[0]["keys"])
                pairs = previous.readings(batch, obs, names)
                matrix = (
                    torch.cat(features.evidence(alphabet, net, pairs, verify=start == 0, notify=notify))
                    .cpu()
                    .numpy()
                )
                assert matrix.shape == (sum(len(q) + len(p) for q, p in pairs), features.TOTAL)
                head = np.ascontiguousarray(matrix[:, : features.HEADS])
                copy = np.frombuffer(base.read(head.size), "u1").reshape(head.shape)
                mismatch = head != copy
                changes += int(mismatch.sum())
                if mismatch.any():
                    max_jump = max(
                        max_jump, int(np.abs(head[mismatch].astype(int) - copy[mismatch]).max())
                    )
                actual.update(head)
                file.write(matrix[:, features.HEADS :].tobytes())
                pos += len(matrix)
                if not start % 2048:
                    print(
                        start + len(batch),
                        pos,
                        counts["tokens"],
                        changes,
                        round(perf_counter() - t0, 2),
                        flush=True,
                    )
            assert base.read(1) == b""
        torch.cuda.synchronize()
        seconds = perf_counter() - t0
        e1 = lens.energy(run.gpus)
        assert (
            prompts.hexdigest() == ref["prompts"] and high == ref["longest"] and counts == ref["counts"]
        )
        assert pos == ref["positions"] == len(obs)
        assert (actual.hexdigest() == ref["measurements"]) == (changes == 0)
        assert bind() == bindings
        card = dict(
            bindings=bindings,
            prompts=prompts.hexdigest(),
            counts=dict(counts),
            longest=high,
            positions=pos,
            fit_attention=ref["measurements"],
            observed_attention=actual.hexdigest(),
            changed_entries=changes,
            max_difference=max_jump,
            checks=checks,
            bytes=BANK.stat().st_size,
            sha256=sha(BANK),
            seconds=seconds,
            model=info,
            versions={k: version(k) for k in ("numpy", "torch", "tiktoken")},
            energy_before=e0,
            energy_after=e1,
            cost=lens.limits(t, run),
        )
    write(OUT, card)
    print("terminal", sha(OUT), card["changed_entries"], card["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
