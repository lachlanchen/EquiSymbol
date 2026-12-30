"""A disposable one-update GPU check. Do not join any held references."""

import sys
from time import perf_counter
import torch

from equisymbol import strip_author as pen, story_writer
from research.continuing_ink import learning as old, train as predecessor
from research.stream_camera import emit as optical
from radial.ilm.tokens import lexicon
from . import learning as l, study as s
from .study import prior, m


def native(book):
    from safetensors.torch import load_file

    saved = prior.read("restore", s.RESTORE)
    assert saved["verified"] and saved["materials"] == s.FIT
    fit = prior.read("continue", saved["fits"]["continue"])
    doc = prior.read("materials", s.FIT)
    model = old.initial(doc, True)
    p = prior.file(fit, "continue/" + predecessor.TABLES)
    model.load_state_dict(load_file(str(p)))
    model.requires_grad_(False).eval()
    assert old.original.signature(model) == fit["terminal"]
    _, sensor = optical.native("cuda:0", False)
    from radial.stream_folio import Folio

    desk = story_writer.Desk(sensor, Folio(book.cells[1:]))
    return desk, model


@torch.inference_mode()
def compare(trunk, delta, ids, book, items):
    lm = trunk.language_model
    mini = [x["prompt"] for x in items]
    batch, widths = l.packet(items, book, ids.device)

    def score():
        return l.prediction(trunk, ids, batch)[1].float()

    reference = score()
    with delta.apply_to(trunk):
        paid = score()
        assert torch.equal(paid, reference)
    first = reference.split(widths)
    starts, mask = pen.pad_prompts(mini, ids.device)
    next_hidden, saved = pen.advance(lm, starts, mask, None)
    first_logits = (
        torch.nn.functional.linear(next_hidden, lm.embed_tokens.weight)
        .index_select(1, ids)
        .float()
    )
    # Match cached continuation on heterogeneously padded prompts to a single full pass.
    token = torch.tensor([[r["answer"][0]] for r in items], device=ids.device)
    next_mask = torch.nn.functional.pad(mask, (0, 1), value=1)
    second, _ = pen.advance(lm, token, next_mask, saved)
    second_logits = (
        torch.nn.functional.linear(second, lm.embed_tokens.weight)
        .index_select(1, ids)
        .float()
    )
    checks = []
    for j, raw in enumerate((first_logits, second_logits)):
        guide = torch.stack([a[j] for a in first])
        delta_max = (raw - guide).abs().amax().item()
        tv = ((raw.softmax(-1) - guide.softmax(-1)).abs().sum(1) * 0.5).tolist()
        assert delta_max < 2 and max(tv) < 0.15
        checks.append(
            dict(
                step=j,
                max_logit=delta_max,
                total_variation=tv,
                choices_equal=int((raw.argmax(-1) == guide.argmax(-1)).sum()),
            )
        )
    new = batch[0].clone()
    width = len(items[0]["prompt"])
    new[0, width] = m.START
    assert batch[0][0, width] != m.START
    again = l.prediction(trunk, ids, (new, *batch[1:]))[1].float()
    assert torch.equal(reference[0], again[0])
    return checks


def main(pin):
    start = s.start(
        "preflight",
        *l.deps(),
        *old.dependencies(),
        prior.path("restore"),
        prior.path("continue"),
        "research/stream_camera/emit.py",
        gpu=True,
    )
    book, rows = l.curriculum(pin)
    orders = l.plan(rows)
    trunk, delta, meta, opt = l.setup()
    digest = l.digest(delta)
    law = m.Distribution(book, "cuda:0")
    checks = compare(trunk, delta, law.ids, book, rows[:3])
    largest = max(orders, key=lambda b: len(b) * max(l.length(rows[i]) for i in b))
    samples = [rows[i] for i in largest]
    t = perf_counter()
    with delta.apply_to(trunk):
        log = l.step(trunk, delta, opt, book, law.ids, samples, 0, len(orders), True)
    wall = perf_counter() - t
    learned = l.digest(delta)
    assert learned != digest
    del opt
    for p in delta.parameters():
        p.grad = None
    delta.eval().requires_grad_(False)
    desk, writer = native(book)
    source = prior.read("source", prior.read("materials", s.FIT)["source"])
    import itertools

    cases = list(itertools.islice(prior.records(source, "sources/train.jsonl.gz"), 2))
    read = [desk.read(r["passage"], r["question"]) for r in cases]
    prompts = []
    for r, record in zip(read, rows[:2], strict=True):
        prompt, unknown = book.project(r, lexicon())
        assert not unknown and tuple(record["prompt"]) == prompt
        prompts.append(prompt)
    author = pen.Author(book, trunk, delta, writer)
    calls = {}
    for mode in pen.CONDITIONS:
        replies = author.answer(prompts, read, mode)
        calls[mode] = []
        for reply in replies:
            seq = reply.trace
            a, b, mix = map(sum, zip(*(t[1:4] for t in seq), strict=True))
            import math

            difference = abs(
                mix - (max(a, b) + math.log1p(math.exp(-abs(a - b))) - math.log(2))
            )
            assert difference < 1e-6
            calls[mode].append(
                dict(
                    marks=len(reply.surface) if reply.surface else 0,
                    actions=len(seq),
                    stop=reply.stop,
                    path_residual=difference,
                )
            )
        assert not delta.in_use
    s.finish(
        "preflight",
        start,
        course=pin,
        model=meta,
        initial=digest,
        discarded=learned,
        teacher_cache=checks,
        steps=len(orders),
        largest=log,
        step_seconds=wall,
        first_two=calls,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
