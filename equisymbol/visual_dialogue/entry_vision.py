"""One model chooses an entry, emits a physical prefix and reads it back to explain it."""

from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
from time import monotonic

import torch

from radial.stream_folio import Folio, png
from radial.stream_shelf import Page, normalized
from equisymbol import visible_prefix as visible
from . import (
    columns,
    glyph_citations,
    ink,
    ink_writer,
    library,
    network,
    prompt,
    reading_edition as edition,
    surface,
    volume,
)

EXPLAIN = (
    "The first image is a numbered reference page. The second image shows the originals already "
    "printed at the beginning of your answer, in reading order. The last image is the question. "
    "Read all three pictures. Now answer the question in its language, in one or two sentences. "
    "Describe a specific difference or relationship when asked. Use only visible evidence from the page. "
    "Say what is missing if necessary. Do not print row numbers or repeat the pictures."
)


class Combined:
    """One page per emitted heading. Supplementary stages do not displace the chosen local ones."""

    def __init__(self, expanded, commons):
        self.local = expanded
        self.atlas = commons

    def lookup(self, head, field="entry"):
        if field != "entry" or not isinstance(head, str):
            return None
        a = self.local.lookup(head)
        b = self.atlas.lookup(head.strip())
        if b is None:
            return a
        if a is None:
            return b
        if a.head != b.head or normalized(head) != normalized(b.head):
            raise ValueError("Conflicting photographic titles")
        pictures = volume.pictures(a)
        present = {p["stage"] for p in pictures}
        add = tuple(item for item in volume.pictures(b) if item["stage"] not in present)
        return Page(a.head, a.sections, tuple(pictures) + add, a.group)

    def picture(self, item):
        # The atlas uses PNG hashes. A book uses the offset into its own immutable tile store.
        if "png" in item and "offset" not in item:
            return self.atlas.picture(item)
        return self.local.picture(item)


@torch.inference_mode()
def select(
    net, proc, query, page, table, *, delta=None, before_feedback=None, intervene=None
):
    """Restrict the *untied* 8B language head to the current alphabet, including the stop."""
    if net.training:
        raise ValueError("Expected the frozen inference model")
    request = columns.query(proc, query, page)
    codes = columns.digits(proc.tokenizer)[: 1 + len(table.rows)]
    pen = library.Pen(table)
    device = net.lm_head.weight.device
    args, _, _ = prompt.batch(net.model, [request], device=device, pad_left=True)
    cache = None
    with delta.apply_to(net.model) if delta is not None else nullcontext():
        for _ in range(columns.MAX_ROWS):
            state = net.model(**args, past_key_values=cache, use_cache=True)
            cache = state.past_key_values
            # Preserve shape, strides and precision of the ordinary autoregressive projection.
            logits = net.lm_head(state.last_hidden_state[:, -1:])[0, 0].float()
            scores = logits[list(codes)].cpu().numpy()

            def show(t, mark):
                if before_feedback is not None:
                    before_feedback(
                        t,
                        surface.Stroke(
                            Folio((mark,) if mark is not None else ()),
                            "picture" if mark is not None else "end",
                            int((scores == scores.max()).sum()),
                        ),
                    )

            chosen = pen.write(scores, intervene=intervene, before_feedback=show)
            if pen.closed:
                break
            value = torch.tensor([[codes[chosen]]], device=device)
            args = network.next_input(
                args["attention_mask"], args["position_ids"], value
            )
            del state, logits
    return pen.finish()


def reread(table, answer):
    """Recover the selected addresses from the complete wire packet alone."""
    packet = visible.from_bytes(answer.packet.payload)
    got = tuple(table.receive(g) for g in packet.ink.cells)
    if got != tuple(k for k in answer.actions if k) or packet.ink != answer.packet.ink:
        raise ValueError("The prefix did not survive transmission")
    return packet, got


def triplet(tokenizer, planes):
    """Bind one source, one returned prefix and one request in that order."""
    if len(planes) != 3 or any(not 1 <= x.length <= prompt.MAX_PREFIX for x in planes):
        raise ValueError("Expected three nonempty views")
    content = [dict(type="image") for _ in planes] + [dict(type="text", text=EXPLAIN)]
    rendered = tokenizer.apply_chat_template(
        [dict(role="user", content=content)], tokenize=False, add_generation_prompt=True
    )
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    if ids.count(prompt.IMAGE_ID) != 3:
        raise ValueError("Incorrect number of visual placeholders")
    lengths = iter(item.length for item in planes)
    expanded = tuple(
        token
        for token in ids
        for _ in range(next(lengths) if token == prompt.IMAGE_ID else 1)
    )
    return prompt.Prompt(expanded, tuple(planes))


def message(proc, page, query, folio):
    view, boxes = visible.sheet(folio)
    marks = prompt.Plane.prepare(proc, view, prompt.PAGE)
    planes = (page, marks, query)
    return triplet(proc.tokenizer, planes), view, boxes


@dataclass(frozen=True)
class Answer:
    title: surface.Answer
    status: str
    sheet: edition.Sheet | None
    selected: library.Reply | None
    words: surface.Answer | None
    positions: int
    method: str
    cost: dict

    @property
    def packet(self):
        if self.words is None:
            return None
        prefix, _ = reread(self.sheet.table, self.selected)
        return visible.concatenate(prefix, self.words.displayed)

    def export(self):
        info = dict(
            method=self.method,
            status=self.status,
            seconds=self.cost,
            title=self.title.record(),
            sheet=None,
            answer=None,
        )
        files = {"title.eqg": self.title.displayed.payload}
        files["title.png"], info["title"]["boxes"] = edition.printed(
            self.title.displayed
        )
        if self.words is not None:
            prefix, numbers = reread(self.sheet.table, self.selected)
            text = self.words.text
            packet = self.packet
            display, loc = self.sheet.render()
            info["sheet"] = dict(self.sheet.describe(), preview_boxes=loc)
            files["sheet.png"] = png(display)
            observed, obs = visible.sheet(prefix.ink)
            files["observed.png"] = png(observed)
            files["prefix.eqg"] = prefix.payload
            files["words.eqg"] = self.words.displayed.payload
            files["answer.eqg"] = packet.payload
            files["answer.png"], boxes = edition.printed(packet)
            aligned = [
                dict(cell=i, step=i, number=k, digest=prefix.ink.cells[i].digest)
                for i, k in enumerate(numbers)
            ]
            if packet.ink.cells[len(numbers) :] != self.words.displayed.ink.cells:
                raise ValueError("Explanation channel changed")
            info["answer"] = dict(
                text="\ufffc" * len(numbers) + text if text is not None else None,
                numbered="".join(f"[{i}]" for i in numbers) + text
                if text is not None
                else None,
                complete=self.words.complete
                and self.selected.stop == "stop"
                and bool(text.strip()),
                stop=self.words.stop if self.selected.stop == "stop" else "prefix_cap",
                hash=packet.ink.fingerprint,
                aligned=aligned,
                boxes=boxes,
                trace=dict(
                    prefix=self.selected.record(),
                    words=self.words.record(),
                    observed_boxes=obs,
                    observation=ink.visual_hash(observed),
                    positions=self.positions,
                ),
            )
        info["files"] = {k: sha256(v).hexdigest() for k, v in files.items()}
        return info, files


def issue(
    net, proc, q, book, *, name="local", limit=192, delta=None, before_feedback=None
):
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not 1 <= limit <= glyph_citations.LIMIT
    ):
        raise ValueError("Use a budget of 1 to 512 writing decisions")
    start = monotonic()
    title = glyph_citations.title(net, proc, q)
    sheet, status = library.read_page(book, title)
    key = monotonic()
    selection = words = None
    positions = 0
    opened = None
    if sheet is not None:
        opened = edition.Sheet(sheet, sheet, dict(kind="book", edition=name))
        page = library.photograph(proc, sheet)
        selection = select(
            net, proc, q, page, sheet, delta=delta, before_feedback=before_feedback
        )
        prefix, _ = reread(sheet, selection)
        request, _, _ = message(proc, page, q, prefix.ink)
        positions = len(request.ids)
    middle = monotonic()
    if selection is not None:

        def tick(i, t, event):
            before_feedback(len(selection.actions) + t, event)

        (words,) = ink_writer.write(
            net,
            [request],
            delta=delta,
            limit=limit,
            before_feedback=tick if before_feedback is not None else None,
        )
    method = "page-first/" + ("ink" if delta is not None else "original")
    return Answer(
        title,
        status,
        opened,
        selection,
        words,
        positions,
        method,
        dict(lookup=key - start, select=middle - key, explain=monotonic() - middle),
    )


class Live:
    """Expose the native answer through the same tab and packet contract."""

    source = None

    def __init__(self, question, answer):
        self.request = question
        self.answer = answer

    @property
    def packet(self):
        return self.answer.packet

    @property
    def reply(self):
        return self

    @property
    def inputs(self):
        return self.answer.selected.actions + self.answer.words.feedback

    def export(self):
        info, files = self.answer.export()
        files["question.png"] = png(self.request.picture())
        info["files"]["question.png"] = sha256(files["question.png"]).hexdigest()
        return info, files
