"""A fixed, sparse visual memory with the coordinates of the complete page.

Selection sees the image once, before any words of a question. Causal indices
in the cache count surviving entries. The rotary coordinates are gathered
from the original view and never inferred from compressed image dimensions.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from . import open_sheet, prompt, reading, reading_field as field, session, sightline
from . import network, surface, site_estimator as policy


def reduced_prefix(positions, first, sites, keep):
    if (
        positions.shape[:2] != (4, 1)
        or not 0 < first < first + sites < positions.shape[-1]
    ):
        raise ValueError("Expected causal index and three original axes")
    addresses = (
        *range(first),
        *(first + i for i in keep),
        *range(first + sites, positions.shape[-1]),
    )
    index = torch.tensor(addresses, device=positions.device)
    pos = positions.index_select(2, index)
    pos[0, 0] = torch.arange(len(addresses), device=positions.device)
    return index, pos


@dataclass(frozen=True)
class Memory:
    content: prompt.Prompt
    keys: object
    plan: policy.Plan

    @property
    def n(self):
        return len(self.content.ids) - self.skipped

    @property
    def skipped(self):
        return self.content.planes[0].length - len(self.plan.keep)

    def continuation(self, net, target):
        full = len(self.content.ids)
        if not (
            self.keys.get_seq_length() == self.n
            and target.ids[:full] == self.content.ids
            and len(target.ids) > full
            and target.planes[0] is self.content.planes[0]
        ):
            raise ValueError("Wrong source or stale cache")
        # Build the full positioned question, including any second image.
        q = session.input_step(net.model, target, session.Past(self.content, self.keys))
        if self.skipped:
            q["position_ids"][0] -= self.skipped
            q["attention_mask"] = q["attention_mask"][:, self.skipped :].contiguous()
        if q["attention_mask"].shape[1] != self.n + q["input_ids"].shape[1]:
            raise ArithmeticError("Question and page prefix disagree")
        return q


@torch.inference_mode()
def prepare(net, root, mode, *, estimator=None, image=None, budget=policy.BUDGET):
    if net.training or len(root.planes) != 1:
        raise ValueError("Use a single-page prefix in evaluation mode")
    view = root.planes[0]
    shape = field.shape(view)
    n = view.length
    first = root.ids.index(prompt.IMAGE_ID)
    if (
        first + n + 1 != len(root.ids)
        or root.ids[first : first + n] != (prompt.IMAGE_ID,) * n
        or root.ids[-1] != net.config.vision_end_token_id
    ):
        raise ValueError("Expected the page prefix alone")
    if mode in policy.DENSE:
        keys = field.prefill(net, root).cache
        return Memory(root, keys, policy.choose(mode, shape))

    body = net.model
    full = session.input_step(body, root)
    (embedding,), deep = body.get_image_features(
        full["pixel_values"], full["image_grid_thw"]
    )
    if not (embedding.shape[0] == n and all(h.shape == embedding.shape for h in deep)):
        raise ValueError("Unaligned vision residuals")
    estimates = None
    if mode in ("response", "mass"):
        if estimator is None:
            raise ValueError("The fitted page estimator is required")
        estimates = estimator.estimate(embedding, shape)
    plan = policy.choose(mode, shape, image=image, prediction=estimates, budget=budget)
    index, pos = reduced_prefix(full["position_ids"], first, n, plan.keep)
    access = torch.tensor(plan.keep, device=body.device)
    ids = full["input_ids"].index_select(1, index)
    marks = ids == prompt.IMAGE_ID
    vectors = body.get_input_embeddings()(ids)
    reduced = embedding.index_select(0, access).to(vectors)
    vectors = vectors.masked_scatter(marks[:, :, None], reduced)
    layers = [v.index_select(0, access) for v in deep]
    out = body.language_model(
        input_ids=None,
        position_ids=pos,
        attention_mask=torch.ones_like(ids),
        inputs_embeds=vectors,
        visual_pos_masks=marks,
        deepstack_visual_embeds=layers,
        use_cache=True,
    )
    mem = Memory(root, out.past_key_values, plan)
    if mem.keys.get_seq_length() != mem.n:
        raise ValueError("Memory has the wrong number of sites")
    return mem


@torch.inference_mode()
def reply(net, memory, target, limit, edit):
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 512:
        raise ValueError("Choose 1 to 512 writing decisions")
    step = memory.continuation(net, target)
    branch = session._expand(memory.keys, 1)
    pen = surface.Surface(before_feedback=edit)
    for i in range(limit):
        out = net.model(**step, use_cache=True, past_key_values=branch)
        branch = out.past_key_values
        scores = net.lm_head(out.last_hidden_state[:, -1])[0].float().cpu().numpy()
        nxt = pen.step(scores)
        if pen.closed or i + 1 == limit:
            break
        step = network.next_input(
            step["attention_mask"],
            step["position_ids"],
            torch.tensor([[nxt]], device=net.device),
        )
        del out
    if memory.keys.get_seq_length() != memory.n:
        raise ArithmeticError("A question changed the original page")
    return pen.finish()


class Page:
    @torch.inference_mode()
    def __init__(self, reader, source, mode, estimator):
        if mode not in policy.MODES:
            raise ValueError("Unknown display budget")
        self.reader = reader
        self._lock = reader.lock
        self._signature = open_sheet._identity(reader)
        self._source = reader.inspect(source)
        image = self._source.picture()
        view = field.plane(reader.proc, image, policy.DENSE.get(mode, policy.LARGE))
        root = session.prefix(
            reader.proc,
            session.View(image, view, self._source.page, self._source.glyphs),
        )
        self._page = prepare(reader.net, root, mode, estimator=estimator, image=image)
        self.plan = self._page.plan
        self.storage = open_sheet.storage(self._page)

    @torch.inference_mode()
    def ask(self, *parts, document=True, sight=False, limit=None, before_feedback=None):
        with self._lock:
            reader, memory = self.reader, self._page
            if reader is None or memory is None:
                raise RuntimeError("Closed page")
            if open_sheet._identity(reader) != self._signature:
                raise RuntimeError("Changed reader")
            if limit is None:
                limit = field.CAP if document else 192
            if document and limit != field.CAP:
                raise ValueError("Use the fixed document budget")
            question = reader.compose(*parts)
            target, line = open_sheet.request(
                reader.proc,
                memory.content.planes[0],
                question,
                document=document,
                sight=sight,
            )
            answer = reply(reader.net, memory, target, limit, before_feedback)
            direct = line is not None
            item = (
                line
                if direct
                else session.View(
                    question.picture(),
                    target.planes[-1],
                    question.page,
                    question.glyphs,
                )
            )
            record = session.Result(
                answer,
                item,
                "retained-sheet",
                len(target.ids) - memory.skipped,
                memory.n,
                False,
                False,
            )
            about = dict(
                reader.about,
                page_prefix=memory.n,
                shared_kv_bytes=self.storage.bytes,
                site_budget=len(self.plan.keep),
                complete_prompt=len(target.ids),
            )
            return sightline.Reply(
                about,
                reading.Turn(question, self._source, direct, record),
                self.plan.mode,
                limit,
                tuple(map(field.shape, target.planes)),
            )

    def close(self):
        with self._lock:
            self.reader = self._page = self._source = None


@contextmanager
def open_page(reader, source, *, mode="response", estimator=None):
    """Open once. A different selection, image or set of weights needs a new page."""
    with reader.lock:
        page = Page(reader, source, mode, estimator)
    try:
        yield page
    finally:
        page.close()
