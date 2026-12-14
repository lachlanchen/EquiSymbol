"""Test each competitive quotation through its stop using the native language model."""

from __future__ import annotations
from math import fsum
from time import perf_counter
import torch

from .stream_interval_likelihood import Likelihood, normalize
from .stream_image_pointer import CELLS, INTERVAL
from .stream_quote_page import restore
from .stream_visual_answer import output

FIT = "5537d5d37ba1ab05daf3426b361ab90fef815591d84a8c2dcc3358f2cfb9daa9"
KEY = "complete"


@torch.inference_mode()
def read(engine, prompt, page):
    """Provide a lower and an upper probability for the same exact winner."""
    if engine.arm != "native":
        raise ValueError("The complete reading option uses the native reader")
    prompt.check()
    page.check()
    q, p = prompt.cells, page.cells
    if len(q) + len(p) > CELLS:
        raise ValueError(f"Use a question and page of at most {CELLS} cells together")
    start = perf_counter()
    with engine.lock:
        evidence = engine.observe([(q, p)])
        if evidence.missing or len(evidence.reading) != 1:
            raise ValueError("Insufficient context to read the complete document")
        spelling = evidence.reading[0]
        first = len(q) * INTERVAL
        scores = engine.layer(evidence.page, evidence.bank, suppress=False)
        z = scores[0, first : first + len(p) * INTERVAL].float().cpu().numpy()
        model = Likelihood("native", engine.net, engine.alphabet)
        plan = model.prepare(*spelling, z)
        required = sum(len(plan.ids) + len(w) for w in plan.paths if plan.fits(w))
        if required > 65536:
            raise ValueError("Too many near-tied spellings to score locally. Use a shorter document.")
        t = perf_counter()
        paths, cost = model.evaluate([plan])
        verdict = normalize(plan, paths[0], z)
        best = verdict["stopped"]
        position = best["address"]
        i = next(j for k, j, s in plan.candidates if k == position)
        trace = paths[0][i]
        # 'sparse' is the probability under the compact law. Under the
        # full model it is an upper bound, with the same exact maximizer.
        chosen = output(engine.joint, p, position, best["sparse"], best["runner"], KEY)
        reply = restore(engine.joint, prompt, page, chosen, spelling, int(evidence.windows[0]))
        summary = dict(
            arm=KEY,
            fit=FIT,
            considered=len(plan.candidates),
            legal=plan.legal,
            distinct=len(plan.paths),
            outside=sum(x is None for x in paths[0]),
            original_address=plan.best,
            first_address=verdict["first"]["address"],
            selected_address=position,
            changed=position != plan.best,
            selected_tokens=len(plan.paths[i]),
            selected_token_logprob=trace,
            complete_logprob=None if trace is None else fsum(trace),
            probability_bounds=[best["full_lower"], best["sparse"]],
            runner_up_sparse=best["runner"],
            probability_is_upper=True,
            base_seconds=t - start,
            additional_seconds=perf_counter() - t,
            work=cost,
        )
        return reply, summary
