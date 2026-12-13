"""Reproduce the first prompt in every experiment condition through the exhaustive pen."""

from __future__ import annotations

from time import perf_counter
from zipfile import ZipFile
import sys
import json
import torch

from radial.stream_partner import CLOSE, OPEN, STOPS
from radial.stream_foreign import Probabilities
from radial.stream_visible_decode import Pen
from research import recount_stream_page_language as check
from research.stream_legend import read, sha, write
from research.stream_runtime import job

run = check.run
data = run.data
HERE = "research/replay_stream_page_language.py"
OUT = data.OUT / "replay.json"


@torch.inference_mode()
def replay(m, q, record, steps):
    p = m.partner
    pen = Pen(m.book, output=lambda i, mark: steps.append(run.summary(mark)))
    state = p._inputs(q)
    for i in range(data.old.CAP[record["task"]]):
        o = p.net.model(return_dict=True, use_cache=True, **state)
        raw = p.net.lm_head(o.last_hidden_state[:, -1])[:, : CLOSE + 1].float()
        raw[:, OPEN] = -torch.inf
        word, _ = pen.choose(Probabilities(raw))
        if word.item() in STOPS:
            break
        state = dict(
            input_ids=word[:, None],
            cache_position=state["cache_position"][-1:] + 1,
            attention_mask=state["attention_mask"].new_ones(1, len(q.ids) + i + 1),
            past_key_values=o.past_key_values,
        )
    doc = m.book.render(pen.ink)
    return dict(
        strokes=steps == record["strokes"],
        feedback=pen.feedback == record["ids"],
        text=m.index.joint.alphabet.spelling.bytes(doc).decode(errors="replace") == record["text"],
        stop=(record["stop"] == "eos") == bool(pen.feedback[-1] in STOPS),
    )


def main(pin, recount):
    t = perf_counter()
    if OUT.exists() or not recount or sha(check.OUT) != recount or read(check.OUT)["freeze"] != pin:
        raise ValueError("Require terminal scores and independent checks")
    h, schedule, requests, answers = run.verified(pin)
    groups = {}
    for q in schedule:
        groups.setdefault((q["task"], q["lang"], q["arm"]), q["key"])
    assert len(groups) == 2 * (len(data.ALL) + len(data.TEXT))
    first = set(groups.values())
    details = []
    with job(0.75) as runtime, ZipFile(data.PHOTOS) as z:
        assert runtime.world == 1 and "4090" in torch.cuda.get_device_name()
        assert h["resources"]["wall_seconds"] < 20100
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        _, joint = data.old.lexicon()
        before = run.energy(runtime.gpus)
        m = run.PageLanguage.load(joint.alphabet.spelling.tiles, device=runtime.device)
        assert m.partner.model_parameters == h["parameters"]
        for r, a in zip(requests, answers, strict=True):
            if r["key"] not in first:
                continue
            photo = z.read(r["image"]) if r["image"] else None
            q = m.prepare(r["text"], photo)
            assert json.loads(json.dumps(q.describe())) == a["prompt"]
            trace = []
            start = perf_counter()
            tests = replay(m, q, a, trace)
            details.append(
                dict(
                    index=a["index"],
                    kind=run.group(r),
                    steps=len(trace),
                    matches=tests,
                    seconds=perf_counter() - start,
                )
            )
            print(len(details), "/", len(first), tests, flush=True)
        after = run.energy(runtime.gpus)
        cost = run.resources(t)
    assert len(details) == len(first)
    result = dict(
        script=sha(HERE),
        freeze=pin,
        recount=recount,
        categories=len(groups),
        originals=len(first),
        steps=sum(u["steps"] for u in details),
        correct=sum(all(u["matches"].values()) for u in details),
        details=details,
        energy_before=before,
        energy_after=after,
        resource=cost,
    )
    write(OUT, result)
    print(sha(OUT), result["correct"], result["originals"], result["steps"], cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
