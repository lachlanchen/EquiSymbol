"""One report image per session. Each response becomes a visible glyph packet."""

from dataclasses import dataclass
from hashlib import sha256
import torch
from . import reading_switch as sw

INSTRUCTION = (
    "Answer each question about the report in this image. Output only the single number in the units used in the report, "
    "or the answer yes or no for a comparison. Express a rate or percentage as a decimal fraction "
    "(for example ten percent is 0.1). Use a leading minus sign for a negative amount. Round to five decimal places "
    "if necessary. Give no explanation or units.\n"
)


def packed(source, history, new):
    if source.marks is not None:
        raise ValueError("Use a photograph of the original report")
    messages = []
    for n, (q, a) in enumerate([*history, (new, None)]):
        parts = []
        text = sw.spelling(q)
        if not text or not text.strip() or "<|" in text:
            raise ValueError("Unrecognized question or reserved token")
        if n == 0:
            parts.append(dict(type="image"))
            text = INSTRUCTION + text
        parts.append(dict(type="text", text=text))
        messages.append(dict(role="user", content=parts))
        if a is not None:
            answer = sw.spelling(a.answer) or ""
            if "<|" in answer:
                raise ValueError("Reserved symbol in the generated history")
            messages.append(
                dict(role="assistant", content=[dict(type="text", text=answer)])
            )
    return messages


def packed_image(source):
    return sw.resize(source.picture(), area=2350000)


@torch.inference_mode()
def call(writer, source, history, question):
    messages = packed(source, history, question)
    proc = writer.processor
    prompt = proc.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image = packed_image(source)
    batch = proc(text=[prompt], images=[image], return_tensors="pt")
    n = int(batch["input_ids"].shape[1])
    if len(batch.get("image_grid_thw", [])) != 1 or n > 12288:
        raise ValueError("Unexpected image packing or too many input pieces")
    fields = {k: v.to("cuda:0") for k, v in batch.items()}
    out = writer.model.generate(
        **fields,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        max_new_tokens=sw.LIMIT,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
    )
    ids = tuple(out[0, n:].tolist())
    if (
        not ids
        or any(i in writer.stops for i in ids[:-1])
        or (ids[-1] not in writer.stops and len(ids) != sw.LIMIT)
    ):
        raise ArithmeticError("Unexpected stop")
    eos = ids[-1] in writer.stops
    text = proc.tokenizer.decode(
        list(ids[:-1] if eos else ids),
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    return sw.Reply(
        "general",
        "eos" if eos else "limit",
        sw.printed(text) if text else None,
        ids=ids,
        details=dict(
            input_pieces=n,
            images=1,
            prompt=sw.tag(prompt.encode()),
            size=list(image.size),
            pixels=sha256(image.tobytes()).hexdigest(),
        ),
    )


@dataclass(frozen=True)
class Turn:
    question: sw.Carrier
    reply: sw.Reply
    plan: dict | None

    def record(self):
        return dict(
            question=sw.card(self.question), reply=self.reply.record(), plan=self.plan
        )


class Session:
    def __init__(self, writer, image, reader=None):
        self.source = sw.observe(image)
        if self.source.marks is not None:
            raise ValueError("Report picture required")
        self.writer = writer
        self.reader = reader
        self.history = []

    def ask(self, question):
        if len(self.history) >= 16:
            raise ValueError("Too many questions in one conversation")
        q = sw.observe(question).marks
        if q is None or not (sw.spelling(q) or "").strip():
            raise ValueError("Supply a typed or readable glyph question")
        plan = None
        if self.reader is not None:
            frames = [item.ink for item, reply in self.history] + [q.ink]
            answers = [
                r.text if r.stop in ("eos", "complete") else None
                for _, r in self.history
            ]
            plan = self.reader.read(frames, answers)
        if plan and plan["program"]:
            reply = sw.Reply(
                "calculation", "complete", sw.printed(plan["program"]["result"])
            )
        else:
            reply = call(self.writer, self.source, self.history, q)
        self.history.append((q, reply))
        return Turn(q, reply, plan)
