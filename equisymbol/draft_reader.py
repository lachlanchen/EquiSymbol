"""Read a photograph into two synchronized glyph streams before asking a question."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from . import reading_switch as sw, paired_capture, stream_camera

ROOT = Path(__file__).resolve().parents[1] / ".local/stream-v1"
EYE = ROOT / "writing-hands/hands.safetensors"
SHAPES = ROOT / "paired-type/grid.json"
HANDS = "6a0b3d8481ff70a9ccd0be298172377ca1d385bd04ca579862f6d19386ec7139"
GRID = "84867a53064acd6a27704a5a2a05192cd351c849eec5ab8f9d0fe535bf17f775"
NOTICE = (
    " The first image is the page and the second the question."
    " A separate camera proposed the following reading."
    " Check the pictures. The reading may contain errors. A square can mean an unidentified mark."
)


def load(device="cuda:0"):
    camera = paired_capture.Camera.load(EYE, HANDS, "pair", SHAPES, GRID, device=device)
    if sum(p.numel() for p in camera.network.parameters()) != 2019774:
        raise ArithmeticError("Unexpected number of parameters")
    return camera


def transcript(proposal):
    return "".join(c if c is not None else "□" for c in proposal.characters)


@dataclass(frozen=True)
class Draft:
    ink: Any
    proposal: Any
    boxes: tuple
    spaces: tuple

    @property
    def text(self):
        return transcript(self.proposal)

    def record(self):
        return dict(
            ink=sw.card(self.ink),
            proposal=sw.card(self.proposal),
            boxes=[list(map(int, row)) for row in self.boxes],
            spaces=list(self.spaces),
            text=self.text,
        )


@torch.inference_mode()
def capture(sensor, picture):
    page = sw.observe(picture)
    if page.marks is not None:
        raise ValueError("An unsegmented image is required")
    seen = stream_camera.observe(sensor, page.source)
    ink, proposal = seen.packets()
    if not (0 < len(seen) == len(ink.ink) == len(proposal.ink)):
        raise ArithmeticError("Unpaired ink")
    return Draft(ink, proposal, seen.boxes, seen.inserted)


def words(question, page):
    # Separate the two control characters if a photographed string happens to
    # begin a reserved token. Never change the glyph stream itself.
    def safe(v):
        return v.replace("<|", "< |")

    if not all(
        isinstance(v, str) and 0 < len(v) <= 4096 and v.strip()
        for v in (question, page)
    ):
        raise ValueError("Empty or oversized transcript")
    return "\nPage:\n" + safe(page) + "\nQuestion:\n" + safe(question)


def prompt(mode, question, page, q, p):
    if mode not in ("marks", "both"):
        raise ValueError("Unknown reading")
    images = []
    msg = sw.INSTRUCTION
    if mode == "both":
        images = [sw.resize(z.picture()) for z in (page, question)]
        msg += NOTICE
    msg += words(q, p)
    parts = [dict(type="image") for _ in images] + [dict(type="text", text=msg)]
    return images, [dict(role="user", content=parts)]


@torch.inference_mode()
def answer(writer, mode, question, page, q, p):
    """Read the proposed text alone or together with the original images."""
    images, turn = prompt(mode, question, page, q, p)
    proc = writer.processor
    render = proc.apply_chat_template(turn, tokenize=False, add_generation_prompt=True)
    batch = proc(text=[render], images=images or None, return_tensors="pt")
    n = int(batch["input_ids"].shape[1])
    if len(batch.get("image_grid_thw", [])) != len(images) or n > 12288:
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
            images=len(images),
            prompt=sw.tag(render.encode()),
            image_sizes=[list(x.size) for x in images],
        ),
    )
