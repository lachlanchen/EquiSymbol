"""Compare the evidence in page images before spending a turn on an answer.

The two paths have a single shared visual prefix. Each finishes on its own
A/B instruction. Only their four output logits participate in the decision.
"""

from __future__ import annotations
import math
from time import perf_counter

STEM = (
    "Read the question in the second image. Can it be answered from specific "
    "evidence visible on the document page in the first image? Look for the "
    "requested facts, including labels, figures and tables. Choose one letter, A or B."
)
YES = "The page gives the evidence needed to answer."
NO = "The page lacks the evidence needed to answer."
K = 5


def alternatives():
    return tuple(f"{STEM}\nA. {a}\nB. {b}" for a, b in ((YES, NO), (NO, YES)))


def contrast(logits):
    (a, b), (c, d) = logits
    delta = ((a - b) + (d - c)) / 2
    if not math.isfinite(delta):
        raise ValueError("Invalid evidence comparison")
    return float(delta)


def best(logits, prior=True):
    """Return a zero-based index in the incoming retrieval order."""
    scores = [
        contrast(row) - (math.log(i + 1) if prior else 0.0)
        for i, row in enumerate(logits)
    ]
    if not 1 <= len(scores) <= K:
        raise ValueError("Expect one to five candidate pages")
    return max(range(len(scores)), key=scores.__getitem__)


def common(ids_a, ids_b, image_id):
    length = next((i for i, (a, b) in enumerate(zip(ids_a, ids_b)) if a != b), None)
    if (
        length is None
        or length == 0
        or image_id in ids_a[length:]
        or image_id in ids_b[length:]
    ):
        raise ValueError("Different photographs or no option contrast")
    return length


def _pair(net, proc, page, question, share):
    import torch
    from equisymbol.visual_dialogue import (
        prompt,
        reading_field as field,
        reference_action,
    )

    if net.training:
        raise ValueError("Page choice requires frozen weights")
    trunk = net.model
    letters = [reference_action.literal(proc.tokenizer, v) for v in "AB"]
    planes = field.plane(proc, page, 2560), field.plane(proc, question, 384)
    sizes = [p.length for p in planes]
    a, b = (
        prompt.Prompt(prompt.script(proc.tokenizer, [None, None, s], sizes), planes)
        for s in alternatives()
    )
    n = common(a.ids, b.ids, prompt.IMAGE_ID)
    x, _, _ = prompt.batch(trunk, [a], device=trunk.device)
    left = trunk(**x, use_cache=share)
    logits1 = net.lm_head(left.last_hidden_state[:, -1])[:, letters]
    if share:
        # Crop only the option-specific keys. Recompute the other instruction's
        # four positional coordinates and check the entire shared prefix.
        cache = left.past_key_values
        if cache.get_seq_length() != len(a.ids):
            raise ArithmeticError("Missing page context")
        cache.crop(n)
        ids = torch.tensor([b.ids], dtype=torch.long)
        pos, _ = prompt.positions(
            trunk, ids, torch.ones_like(ids), torch.tensor([p.grid for p in planes])
        )
        if cache.get_seq_length() != n or not torch.equal(
            pos[..., :n], x["position_ids"][..., :n].cpu()
        ):
            raise ArithmeticError("Visual prefix does not agree")
        args = dict(
            input_ids=ids[:, n:].to(trunk.device),
            position_ids=pos[..., n:].to(trunk.device),
            past_key_values=cache,
        )
    else:
        args, _, _ = prompt.batch(trunk, [b], device=trunk.device)
    right = trunk(**args, use_cache=False)
    logits2 = net.lm_head(right.last_hidden_state[:, -1])[:, letters]
    pair = torch.cat((logits1, logits2), dim=0).float().cpu().tolist()
    return dict(
        logits=pair,
        margin=contrast(pair),
        planes=sizes,
        lengths=[len(a.ids), len(b.ids)],
        shared=n if share else 0,
    )


def vote(app, page, question, *, share=True):
    """Use the original model. A writing adapter must never affect this vote."""
    import torch
    from equisymbol import reading_recipes
    from . import pages

    start = perf_counter()
    if app.writer is None:
        raise ValueError("An evidence vote needs a writer")
    with app.lock, app.writer._lock:
        if app.writer._writers is None:
            raise RuntimeError("Closed writer")
        with reading_recipes.writer(
            app.writer._writers.app, "original"
        ) as writer, writer.lock, torch.inference_mode():
            result = _pair(writer.net, writer.proc, page, question, share)
    return dict(
        **result,
        page=pages.identity(page),
        question=pages.identity(question),
        seconds=perf_counter() - start,
    )
