"""The daily client uses one visual reader and one local general model.

A request supplies its own previous turns. There is no process-wide conversation
or message store. Every string passed to the writer has made the glyph trip.
"""

from __future__ import annotations

from contextlib import nullcontext
import threading
from time import perf_counter

from .. import immediate as wire

GENERATE = 768
WINDOW = 12288
MAX_TURNS = 16
MAX_HISTORY = 24000


class Cancelled(Exception):
    pass


class BadInput(ValueError):
    """A short reason code, safe to show without including submitted content."""


def check(token):
    if token is not None and token.is_set():
        raise Cancelled


def request(row):
    if not isinstance(row, dict) or not {"mode", "question"} <= row.keys() <= {
        "mode",
        "question",
        "page",
        "history",
    }:
        raise BadInput("input")
    page, past, mode = row.get("page"), row.get("history", []), row["mode"]
    if mode not in ("ask", "read", "native") or not isinstance(past, list):
        raise BadInput("input")
    if mode != "ask" and (past or page is None):
        raise BadInput("page")
    if len(past) >= MAX_TURNS:
        raise BadInput("length")
    total = 0
    turns = []
    for pair in past:
        if not isinstance(pair, dict) or set(pair) != {"question", "answer"}:
            raise BadInput("input")
        value = pair["answer"]
        if not isinstance(value, str) or not 0 < len(value) <= 8192 or "<|" in value:
            raise BadInput("history")
        total += len(value)
        old = wire.field(pair["question"])
        total += len(old) if not isinstance(old, bytes) else 1
        turns.append((old, value))
    if total > MAX_HISTORY:
        raise BadInput("length")
    return (
        mode,
        wire.field(row["question"]),
        None if page is None else wire.field(page),
        turns,
    )


def pdf_page(row):
    from ..document_eye import library
    from radial.stream_folio import png

    if not isinstance(row, dict) or set(row) != {"document", "number"}:
        raise BadInput("pdf")
    data = wire.field(row["document"])
    number = row["number"]
    if (
        not isinstance(data, bytes)
        or not data.startswith(b"%PDF-")
        or isinstance(number, bool)
        or not isinstance(number, int)
    ):
        raise BadInput("pdf")
    with library.pdf(data) as doc:
        if not 1 <= number <= len(doc):
            raise BadInput("pdf")
        im = library.render(doc, number - 1)
        return dict(
            number=number,
            pages=len(doc),
            image=wire.encode(png(im)),
            size=list(im.size),
        )


def display(packet):
    from .. import reading_switch as sw

    if packet is None:
        return None
    try:
        proof, cells = sw.print_run.proof(packet.ink)
        payload = sw.png(proof)
    except ValueError:
        # An unusually tall, narrow reply can exceed the single raster bound.
        # Its entire EQG stream remains available without shortening the text.
        return dict(eqg=wire.encode(packet.payload), png=None)
    return dict(
        png=wire.encode(payload),
        eqg=wire.encode(packet.payload),
        cells=cells,
        sha=sw.tag(payload),
    )


class WriterStream:
    """Intercept generation. The first put is the entire prompt, never a reply."""

    def __init__(self, tokenizer, stops, pulse, cancel, started):
        self.tokenizer = tokenizer
        self.stops = stops
        self.pulse = pulse
        self.cancel = cancel
        self.started = started
        self.prefix = None
        self.ids = []
        self.first = None
        self.last = -1.0
        self.finished = False

    def put(self, values):
        check(self.cancel)
        if self.prefix is None:
            if values.ndim != 2 or values.shape[0] != 1:
                raise ArithmeticError("Expected one visual prompt")
            self.prefix = int(values.shape[1])
            return
        if values.numel() != 1 or self.finished:
            raise ArithmeticError("Expected one next symbol")
        self.ids.append(int(values.item()))
        now = perf_counter() - self.started
        if self.first is None:
            self.first = now
        if self.pulse and self.ids[-1] not in self.stops and now - self.last >= 0.085:
            text = decode(self.tokenizer, self.ids)
            # Never treat the replacement mark inside an unfinished UTF-8
            # sequence as a committed glyph. The final answer is decoded once.
            if text and not text.endswith("\ufffd"):
                self.pulse(text)
                self.last = now

    def end(self):
        check(self.cancel)
        self.finished = True


def decode(tokenizer, ids):
    return tokenizer.decode(
        list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False
    )


def put_content(view, images, parts, *, page=False):
    from .. import reading_switch as sw

    text = sw.spelling(view.marks)
    if text is not None and "<|" not in text:
        if page:
            text = "Source document:\n" + text + "\n\nQuestion:\n"
        parts.append(dict(type="text", text=text))
        return
    if len(images) >= 4:
        raise BadInput("pictures")
    images.append(sw.resize(view.picture(), area=2_359_296 if page else 1_048_576))
    parts.append(dict(type="image"))
    if not page:
        message = (
            "The last image contains my question. Read and answer it directly."
            if page is False and view.marks is not None
            else "Read the last picture. Answer the question shown in it, or describe it briefly if it contains no question."
        )
        parts.append(dict(type="text", text=message))


def conversation(page, history, question, token):
    from .. import reading_switch as sw

    turns = []
    photos = []
    observed = 0
    p = sw.observe(page) if page is not None else None
    for i, (q, answer) in enumerate([*history, (question, None)]):
        check(token)
        parts = []
        if p is not None and i == 0:
            put_content(p, photos, parts, page=True)
        seen = sw.observe(q)
        put_content(seen, photos, parts)
        turns.append(dict(role="user", content=parts))
        observed += len(seen.marks.ink) if seen.marks else 1
        if answer is not None:
            previous = sw.spelling(sw.printed(answer))
            turns.append(
                dict(role="assistant", content=[dict(type="text", text=previous)])
            )
    return turns, photos, sw.card(p.marks) if p else None, sw.card(seen.marks), observed


def speak(writer, page, history, question, pulse, cancel):
    from .. import reading_switch as sw

    started = perf_counter()
    messages, images, source, q, signs = conversation(page, history, question, cancel)
    proc = writer.processor
    rendered = proc.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    check(cancel)
    cpu = proc(text=[rendered], images=images or None, return_tensors="pt")
    n = int(cpu["input_ids"].shape[1])
    if n > WINDOW:
        raise BadInput("length")
    if len(cpu.get("image_grid_thw", [])) != len(images):
        raise ArithmeticError("Image packing")
    batch = {k: v.to("cuda:0") for k, v in cpu.items()}
    output = WriterStream(proc.tokenizer, writer.stops, pulse, cancel, started)
    check(cancel)
    values = writer.model.generate(
        **batch,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        max_new_tokens=GENERATE,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        streamer=output,
    )
    generation = perf_counter() - started
    check(cancel)
    ids = tuple(values[0, n:].tolist())
    if (
        output.prefix != n
        or not output.finished
        or not ids
        or tuple(output.ids) != ids
        or any(i in writer.stops for i in ids[:-1])
        or (ids[-1] not in writer.stops and len(ids) != GENERATE)
    ):
        raise ArithmeticError("Unexpected generation")
    eos = ids[-1] in writer.stops
    raw = decode(proc.tokenizer, ids[:-1] if eos else ids)
    packet = sw.printed(raw) if raw else None
    reply = sw.Reply(
        "general",
        "eos" if eos else "limit",
        packet,
        ids=ids,
        details=dict(
            input_pieces=n,
            questions=len(history) + 1,
            signs=signs,
            photos=len(images),
            source=source,
            question=q,
            rendered=sw.tag(rendered.encode()),
            image_sizes=[list(im.size) for im in images],
        ),
    )
    result = dict(
        reading=sw.Reading(
            reply, None, "conversation", q["sha"] if q else None
        ).record(),
        images={},
        first_ms=output.first * 1000,
        generate_ms=generation * 1000,
    )
    if packet:
        result["images"]["answer"] = display(packet)
    return result


class Native:
    def __init__(self, core):
        self.core = core

    def ask(self, question, page):
        return self.core.ask(question, page, arm="native")


def assemble(size):
    """Restore each distinct set of weights exactly once."""
    import torch
    from .. import reading_switch as sw
    from .. import page_auto, ink_choice

    if size not in ("2b", "8b", "native"):
        raise ValueError("Unknown writer")
    if size == "native":
        return sw.Reader.load(native_only=True), None
    if size == "2b":
        core = page_auto.Auto.load()
        from ..setup_reader import base

        return core, base.REV
    from research.reading_field import fetch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    reader = sw.Reader.load(native_only=True)
    selector = ink_choice.restore("photo", page_auto.PHOTO, "cuda:0")
    files = fetch.spec()
    for name, rec in files["files"].items():
        fetch.verify(fetch.SOURCE / name, rec)

    # Companion.ask uses exactly these processor, network and stop fields.
    class Large(sw.Companion):
        def __init__(self):
            self.processor = AutoProcessor.from_pretrained(
                fetch.SOURCE, local_files_only=True
            )
            self.model = (
                Qwen3VLForConditionalGeneration.from_pretrained(
                    fetch.SOURCE,
                    dtype=torch.bfloat16,
                    local_files_only=True,
                    attn_implementation="sdpa",
                    use_safetensors=True,
                )
                .eval()
                .requires_grad_(False)
                .to("cuda:0")
            )
            self.stops = tuple(self.model.generation_config.eos_token_id)
            if (
                self.stops != (151645, 151643)
                or self.processor.tokenizer.eos_token_id not in self.stops
            ):
                raise ArithmeticError("Unknown generation stops")

    return sw.Reader(selector, reader.native, Large()), files["revision"]


class Desk:
    def __init__(self, core, size, revision):
        self.core = core
        self.size = size
        self.revision = revision
        self.lock = threading.Lock()

    @classmethod
    def load(cls, size):
        import torch

        torch.set_num_threads(1)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
        torch.cuda.set_per_process_memory_fraction(0.925, 0)
        core, rev = assemble(size)
        torch.cuda.synchronize()
        return cls(core, size, rev)

    def about(self):
        from .. import page_auto, reading_switch as sw

        return dict(
            native="EquiSymbol Lines",
            weights=sw.LINES,
            selector=page_auto.PHOTO if self.core.companion is not None else None,
            writer=self.size,
            revision=self.revision,
            turns=MAX_TURNS,
            output=GENERATE,
            window=WINDOW,
            bytes=wire.LIMIT,
        )

    def answer(self, row, pulse=None, cancel=None):
        import torch

        started = perf_counter()
        mode, q, p, history = request(row)
        with self.lock, (
            torch.inference_mode() if self.core.companion is not None else nullcontext()
        ):
            check(cancel)
            if mode == "ask":
                if self.core.companion is None:
                    raise BadInput("writer")
                out = speak(self.core.companion, p, history, q, pulse, cancel)
            else:
                engine = self.core if mode == "read" else Native(self.core)
                out = wire.read(
                    engine, {"question": row["question"], "page": row["page"]}
                )
            check(cancel)
            out["duration_ms"] = (perf_counter() - started) * 1000
            out["mode"] = mode
            out["model"] = (
                self.size
                if out["reading"]["reply"]["engine"] == "general"
                else "native"
            )
            return out
