"""Grade frozen answer glyphs, then measure likelihood with fixed natural prefixes."""

from __future__ import annotations

from collections import defaultdict
import math
import sys
import time
import base64

import numpy as np
import torch

from radial.stream_exchange import loads
from radial.stream_codec import END
from radial.stream_output import output
from radial.stream_actions import Alphabet
from radial.stream_factor_code import VisualChannel
from radial.stream_partner import ENTRIES
from radial.stream_page_question import frame
from .native_transfer import chrf
from .stream_ancient_material import roster, normalized
from .calibrate_stream_columns import cpu, receipt
from .emit_stream_ancient_qa import (
    finish,
    questions,
    NAMES,
    Q,
    AREA,
    CAP,
    ROSTER,
    LOCAL,
    INSTRUCTION,
    DEPLOY,
    ARMS,
    Model,
    sha,
    key,
    write,
    checked,
    save_rows,
    sealed,
)

SUMMARY = Q / "result.json"
CONTRASTS = (
    [("compact/columns", "compact/" + x) for x in ("old", "columns_other", "none")]
    + [("partner/combined", "partner/" + x) for x in ("photo", "combined_other", "question")]
    + [("partner/glyphs", "partner/" + x) for x in ("reading", "photo", "glyphs_other")]
)


def score(text, stop, target):
    valid = isinstance(text, str)
    ended = valid and stop == "eos"
    sim = chrf(text, target) if valid else 0.0
    return dict(
        valid=valid,
        eos=stop == "eos",
        strict=bool(ended and normalized(text) == normalized(target)),
        similarity=sim,
        stopped=sim * ended,
        length=len(text) if valid else 0,
        ref=len(target),
    )


def contrast(report, draws):
    alt = {}
    for a, b in CONTRASTS:
        v = np.array([r["stopped"] for r in report[a]]) - np.array([r["stopped"] for r in report[b]])
        d = v.reshape(-1, 2).mean(axis=1)
        alt[a + "-" + b] = dict(
            mean=d.mean().item(),
            gains=int((v > 0).sum()),
            losses=int((v < 0).sum()),
            interval=np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist(),
        )
    return alt


def surfaces(agent, rows):
    channels = {
        "compact": agent.channel,
        "partner": VisualChannel(Alphabet.qwen(agent.joint.alphabet.spelling)),
    }
    replies = {}
    for row in rows:
        arm = row["arm"]
        who = arm.split("/")[0]
        observed = row["output"]
        page = agent.joint.read(
            loads(base64.b64decode(row["display"], validate=True), agent.joint)
        ).cells
        original = output(
            channels[who],
            observed["actions"],
            observed["stop"],
            entries=None if who == "compact" else ENTRIES,
        )
        if (
            page.fingerprint != original.visible.fingerprint
            or page.fingerprint != observed["rejoined"]
            or original.tiles.fingerprint != observed["visual_actions"]
            or original.raw.hex() != observed["utf8_hex"]
            or original.text != observed["generated_text"]
        ):
            raise ValueError("An emitted answer changed")
        pair = (arm, row["ordinal"])
        assert pair not in replies
        replies[pair] = original.text
    return replies


@torch.inference_mode()
def likelihood(decoder, prefix, flags, y):
    """Log likelihood of the whole fixed target. Generated tokens have no copy role."""
    tape = prefix + y[:-1]
    token = torch.tensor([tape], device=decoder.device)
    h = decoder.hidden(token, {})
    n = len(y)
    logits = decoder.readout(h[:, -n:])
    labels = token.new_tensor([y])
    ordinary = -torch.log_softmax(logits.float(), -1).gather(2, labels[:, :, None]).view(-1)
    if decoder.address is None:
        return math.fsum(ordinary.tolist())
    eligible = torch.tensor([flags + [False] * (len(y) - 1)], device=decoder.device)
    head = decoder.address
    branch = head.key(h)
    avail = eligible.expand(n, -1)
    d = head.step(h[0, -n:], branch.expand(n, -1, -1), logits[0], token.expand(n, -1), avail)
    target = d.probability.gather(1, labels[0, :, None]).flatten()
    if not (target > 0).all().item():
        raise FloatingPointError("Check underflow at reference")
    return -math.fsum(target.double().log().tolist())


def pairs(costs):
    count = len(costs)
    if not count:
        return dict(eligible=0)
    result = {}
    for name in ["columns", "old"]:
        terms = []
        for book in costs:
            terms.append(math.fsum(r[name + "_other"] - r[name] for r in book))
        result[name] = dict(
            correct=sum(x > 1e-6 for x in terms),
            ties=sum(abs(x) <= 1e-6 for x in terms),
            wrong=sum(x < -1e-6 for x in terms),
        )
    total = sum(r["targets"] for b in costs for r in b)
    by_view = {name: math.fsum(r[name] for b in costs for r in b) / total for name in NAMES}
    return dict(
        eligible=count,
        targets=total,
        assignment=result,
        nats=by_view,
        saved_vs_others={k: v - by_view["columns"] for k, v in by_view.items()},
    )


def main(pin):
    start = time.perf_counter()
    cg = cpu()
    if SUMMARY.exists():
        raise FileExistsError(SUMMARY)
    out, spec, rows = finish(pin)
    agent, _ = Model.load(DEPLOY, expected=spec["model"]["card"], device="cpu", with_shelf=False)
    ledger = defaultdict(list)
    try:
        recovered = surfaces(agent, rows)
        _, vision = sealed(spec["optics"])
        m = roster(ROSTER)
        ys = [t[1] for t in checked(LOCAL / "test.json", m["private"]["test"])]
        assert [key(y) for y in ys] == [x["answer"] for x in m["cases"]["test"]]
        qs = [INSTRUCTION + s for s in questions()]
        n = len(qs)
        by_key = {}
        for row in rows:
            k, a = row["ordinal"], row["arm"]
            assert key(qs[k]) == row["ask"] and len(ledger[a]) == k
            stats = score(recovered[a, k], row["output"]["stop"], ys[k])
            stats.update(seconds=row["seconds"], ordinal=k, steps=len(row["output"]["actions"]))
            ledger[a].append(stats)
            by_key[k, a] = row["request"]
        costs = []
        skipped = []
        codec = agent.model.codec
        for i in range(0, n, 2):
            calls = []
            for j in (i, i + 1):
                y = [*codec.encode(ys[j]), END]
                requests = {}
                for name in NAMES:
                    observed = by_key[j, "compact/" + name]
                    mode = name.removesuffix("_other")
                    src = vision[j ^ int(name.endswith("_other"))]
                    inputs = None if name == "none" else src[mode]["text"]
                    ids, flags, amount = frame(codec, inputs, qs[j], limit=CAP)
                    assert observed == dict(ids=ids, flags=flags, amount=amount)
                    requests[name] = (ids, flags)
                calls.append((y, requests))
            if any(len(y) + len(ids) - 1 > 1024 for y, req in calls for ids, _ in req.values()):
                skipped.append(i)
                continue
            costs.append(
                [
                    dict(
                        targets=len(y),
                        **{k: likelihood(agent.model.decoder, *v, y) for k, v in req.items()},
                    )
                    for y, req in calls
                ]
            )
            if i % 12 == 0:
                print(i, len(costs), time.perf_counter() - start, flush=True)
        assert len(costs) + len(skipped) == n // 2
    finally:
        agent.close()
    draws = np.random.Generator(np.random.PCG64(20270103)).integers(0, n // 2, (10000, n // 2))
    diffs = contrast(ledger, draws)
    adoption = {
        a: all(diffs[c + "-" + d]["interval"][0] > 0 for c, d in CONTRASTS if c == a)
        for a in ("compact/columns", "partner/combined")
    }
    summary = {}
    for a in ARMS:
        vals = ledger[a]
        assert len(vals) == n
        z = dict(
            count=n,
            **{s: sum(r[s] for r in vals) for s in ("valid", "eos", "strict", "steps", "seconds")},
            **{s: math.fsum(r[s] for r in vals) / n for s in ("length", "ref", "similarity", "stopped")},
        )
        use = [by_key[i, a]["amount"] for i in range(n)]
        if a.startswith("compact/"):
            z.update(
                shortened=sum(r["original"] > r["kept"] for r in use),
                kept=sum(r["kept"] for r in use),
                original=sum(r["original"] for r in use),
            )
        else:
            z.update(
                no_cells=sum(r["cells"] == 0 for r in use),
                over_limit=sum(r["cells"] > 1024 for r in use),
            )
        summary[a] = z
    write(
        SUMMARY,
        dict(
            freeze=pin,
            code=sha(__file__),
            books=n // 2,
            conditions=summary,
            contrasts=diffs,
            adoption=adoption,
            probability=pairs(costs),
            omitted_books=len(skipped),
            private=save_rows(
                AREA / "grades.jsonl.gz", [dict(scores=ledger, costs=costs, skipped=skipped)]
            ),
            resources=receipt(cg, start),
        ),
    )
    print("terminal", sha(SUMMARY), adoption, pairs(costs), receipt(cg, start))


if __name__ == "__main__":
    main(sys.argv[1])
