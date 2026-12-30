"""One request for a short answer on a page, with a native visual reader and an optional local companion."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import threading
from typing import Any

import torch
from PIL import Image, ImageOps

from radial.ilm.tokens import lexicon, Pieces
from radial.stream_folio import Folio, TAG, png
from . import one_field, quick_reading, stream_camera, turn_reader
from .document_eye.pages import photo
from .visible_reply import Carrier
from .visual_dialogue import print_run

ROOT = Path(__file__).resolve().parents[1]
SELECTOR = ROOT / ".local/stream-v1/one-field/choice.safetensors"
VISION = "13119f7246f0b33239ad4edffee3d5aac9ea50fa35bb9f1773a35ef7d1562520"
WEIGHTS = ROOT / ".local/stream-v1/marked-evidence/root"
LINES = "6fb94499dea0ce542282d7e88202a8c0968f8b2077e29da9ba696fa3ddf414a3"
LIMIT = 96
INSTRUCTION = "Give just the shortest answer to the question from the first image. Keep the original language and spelling. Do not explain."
TEXT = INSTRUCTION + " Question: "
PICTURE = INSTRUCTION + " The question is printed in the second image."
ARMS = ("native", "general", "switch")
DIGEST = "reading-switch/1"
CAMERA_LIMITS = frozenset(
    {
        "This block is too long",
        "No readable line",
        "Use a readable block up to 4,096 glyphs",
        "Question longer than 256 marks",
        "Use a page with 1 to 4096 marks",
        "The question exceeds 256 marks",
        "Use a question with 1 to 256 marks",
        "Use fewer text lines",
        "Supply a bounded page",
        "Too many printed blocks on one page",
        "More proposals than observed columns",
        "Invalid line width",
        "Invalid line box",
        "Invalid frame path",
    }
)


def tag(raw):
    return sha256(raw).hexdigest()


def printed(text):
    """Use the same press at the input and after general generation."""
    word = lexicon()
    if not isinstance(text, str) or len(text) > 8192:
        raise ValueError("Use at most 8192 signs")
    ink = word.alphabet.spelling.render(text.encode("utf8")).strip_labels()
    packet = Carrier.make(word, ink)
    if spelling(packet) != text or packet.corrections:
        raise ArithmeticError("Spelling does not round-trip through the native press")
    return packet


def spelling(packet):
    return None if packet is None or packet.unidentified else "".join(packet.characters)


@dataclass
class Field:
    data: Carrier | Image.Image

    @property
    def marks(self):
        return self.data if isinstance(self.data, Carrier) else None

    @property
    def source(self):
        return self.data.ink if self.marks is not None else self.data

    def picture(self):
        return (
            photo(print_run.proof(self.data.ink)[0])
            if self.marks is not None
            else self.data
        )


def observe(raw):
    """Explicit cell frames carry positions. Ordinary images have no supplied cuts."""
    if isinstance(raw, Path):
        if not 0 < raw.stat().st_size <= 32 << 20:
            raise ValueError("Use a file up to 32 MiB")
        raw = raw.read_bytes()
    if isinstance(raw, (tuple, list)):
        raw = Pieces.native(raw)
    if isinstance(raw, Pieces):
        raw = raw.text
    if isinstance(raw, str):
        carrier = printed(raw)
    elif isinstance(raw, Carrier):
        carrier = Carrier.receive(lexicon(), raw.payload)
    elif isinstance(raw, Folio):
        carrier = Carrier.make(lexicon(), raw)
    elif isinstance(raw, bytes) and raw.startswith(b"eqglyph\x01"):
        carrier = Carrier.receive(lexicon(), raw)
    elif isinstance(raw, bytes) and raw.startswith(b"eqsign\x00\x01"):
        from .sign_register import unpack

        carrier = Carrier.make(lexicon(), unpack(raw).folio)
    else:
        if isinstance(raw, bytes):
            if not 0 < len(raw) <= 32 << 20:
                raise ValueError("Use a file up to 32 MiB")
            with Image.open(BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as im:
                return observe(im)
        if (
            not isinstance(raw, Image.Image)
            or getattr(raw, "n_frames", 1) != 1
            or raw.width * raw.height > 48_000_000
            or max(raw.size) > 16384
            or min(raw.size) < 1
        ):
            raise ValueError(
                "Supply one photograph up to 48 megapixels and 16384 per side"
            )
        if (
            raw.width >= 10
            and raw.height >= 10
            and raw.crop((0, 0, 4, 2)).convert("RGBA").tobytes() == TAG.tobytes()
        ):
            carrier = Carrier.make(lexicon(), Folio.read(raw).strip_labels())
        elif raw.width * raw.height > 32_000_000:
            # Rectangles always refer to the returned, upright working page.
            # Leave explicit glyph frames alone: resampling changes their payload.
            image = ImageOps.exif_transpose(raw).convert("RGBA")
            return Field(resize(image, area=32_000_000))
        else:
            return Field(photo(raw))
    if not len(carrier.ink):
        raise ValueError("Empty input")
    return Field(carrier)


def card(packet):
    if packet is None:
        return None
    return dict(
        sha=tag(packet.payload),
        pixels=packet.ink.fingerprint,
        marks=len(packet.ink),
        unidentified=len(packet.unidentified),
    )


@dataclass(frozen=True)
class Reply:
    engine: str
    stop: str
    answer: Carrier | None
    original: Carrier | None = None
    region: tuple = ()
    span: tuple | None = None
    ids: tuple = ()
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self):
        return spelling(self.answer)

    def record(self):
        """All spellings in this record come from the visible return."""
        return dict(
            engine=self.engine,
            stop=self.stop,
            text=self.text,
            answer=card(self.answer),
            original=card(self.original),
            region=[list(map(int, b)) for b in self.region],
            span=None if self.span is None else list(map(int, self.span)),
            ids=list(self.ids),
            details=self.details,
        )

    def save(self, target):
        """Save both kinds of ink and a reversible explicit rectangle map."""
        root = Path(target)
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
        doc = self.record()
        docs = {}
        for name, part in [("answer", self.answer), ("original", self.original)]:
            if part is None:
                continue
            picture, cells = print_run.proof(part.ink)
            raw = png(picture)
            docs[name] = dict(image=tag(raw), cells=cells)
            (root / (name + ".png")).write_bytes(raw)
            (root / (name + ".eqg")).write_bytes(part.payload)
        doc.update(files=docs, format=DIGEST)
        (root / "reply.json").write_text(
            json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf8",
        )
        return doc


def resize(image, area=4_194_304):
    """Preserve aspect ratio, with bounded area and padding for very narrow strips."""
    w, h = image.size
    if max(w, h) > min(w, h) * 128:
        side = math.ceil(max(w, h) / 128)
        frame = Image.new("RGB", (max(w, side), max(h, side)), "white")
        frame.paste(image, (0, 0))
        image = frame
        w, h = image.size
    s = math.sqrt(area / (w * h))
    return (
        image
        if s >= 1
        else image.resize(
            (max(1, int(w * s)), max(1, int(h * s))), Image.Resampling.LANCZOS
        )
    )


def pack(question, page):
    q = spelling(question.marks)
    images = [resize(page.picture())]
    # Control strings are never supplied to the model as template components.
    if q is None or "<|" in q:
        images.append(resize(question.picture()))
        text = PICTURE
    else:
        text = TEXT + q
    content = [dict(type="image") for _ in images] + [dict(type="text", text=text)]
    return images, [dict(role="user", content=content)]


class Companion:
    def __init__(self):
        from . import setup_reader
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        folder = setup_reader.base.ROOT
        setup_reader.verify(folder)
        self.processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
        self.model = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                folder,
                local_files_only=True,
                use_safetensors=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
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
            raise ValueError("Unknown companion configuration")

    def ask(self, question, page):
        images, turn = pack(question, page)
        p = self.processor
        render = p.apply_chat_template(turn, tokenize=False, add_generation_prompt=True)
        batch = p(text=[render], images=images, return_tensors="pt")
        pieces = int(batch["input_ids"].shape[1])
        if len(batch["image_grid_thw"]) != len(images) or pieces > 12288:
            raise ValueError("Unexpected image packing or too many input pieces")
        fields = {k: v.to("cuda:0") for k, v in batch.items()}
        out = self.model.generate(
            **fields,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            max_new_tokens=LIMIT,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
        )
        ids = tuple(out[0, pieces:].tolist())
        if (
            not ids
            or self.stops[0] in ids[:-1]
            or self.stops[1] in ids[:-1]
            or (ids[-1] not in self.stops and len(ids) != LIMIT)
        ):
            raise ArithmeticError("Unexpected generation stop")
        eos = ids[-1] in self.stops
        text = p.tokenizer.decode(
            list(ids[:-1] if eos else ids),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        # Never add an explanation, fix a digit or select a piece of an answer.
        return Reply(
            "general",
            "eos" if eos else "limit",
            printed(text) if text else None,
            ids=ids,
            details=dict(
                input_pieces=pieces,
                images=len(images),
                prompt=tag(render.encode()),
                image_sizes=[list(x.size) for x in images],
            ),
        )


@dataclass(frozen=True)
class Reading:
    reply: Reply
    logit: float | None
    decision: str
    question_sha: str | None

    def record(self):
        return dict(
            reply=self.reply.record(),
            logit=self.logit,
            decision=self.decision,
            question_ink=self.question_sha,
        )


class Reader:
    """Decide once per page. Never use the wording of a proposed reply to switch paths."""

    def __init__(self, selector, native, companion):
        self.selector = selector
        self.native = native
        self.companion = companion
        self.lock = threading.RLock()

    @classmethod
    def load(cls, *, native_only=False, device="cuda:0", graphs=True):
        from safetensors.torch import load

        if device not in ("cuda:0", "cpu") or (device == "cpu" and not native_only):
            raise ValueError("Choose the first visible GPU, or CPU in native-only mode")
        data = SELECTOR.read_bytes()
        if tag(data) != VISION:
            raise ValueError("Unexpected camera selector")
        module = one_field.Layout()
        module.load_state_dict(load(data), strict=True)
        selector = module.eval().requires_grad_(False).to(device)
        base = turn_reader.Reader.load(
            sha256=LINES, root=WEIGHTS, device=device, graphs=graphs and device != "cpu"
        )
        sensor = stream_camera.Reader.load(device=device, shared=base).sensor
        return cls(
            selector,
            quick_reading.Reader(base, sensor, indexed=True),
            None if native_only else Companion(),
        )

    def _native(self, question, page):
        # Only camera and input geometry rejections are eligible for deferral.
        try:
            session = self.native.open(page.source)
            step = session.ask(question.source)
        except ValueError as err:
            if str(err) not in CAMERA_LIMITS:
                raise
            return Reply("native", "rejected", None, details=dict(reason=str(err)))
        out = step.output
        if step.turns != 1 or step.previous:
            raise ArithmeticError("This request should have an empty history")
        orig, proposed = out.packets()
        return Reply(
            "native",
            "complete",
            proposed,
            orig,
            tuple(out.boxes or ()),
            None if out.word is not None else (out.left, out.right),
            details=dict(
                bank=None if out.word is None else int(out.word),
                probability=float(out.probability),
            ),
        )

    @torch.inference_mode()
    def ask(self, question, page, *, arm=None):
        with self.lock:
            if arm is None:
                arm = "switch" if self.companion is not None else "native"
            if arm not in ARMS or (arm != "native" and self.companion is None):
                raise ValueError("Unknown or unavailable reader")
            q, p = observe(question), observe(page)
            if q.marks is not None and len(q.marks.ink) > 2048:
                raise ValueError("Use a question up to 2048 signs")
            direct = p.marks is not None
            h = tag(q.marks.payload) if q.marks is not None else None
            if arm == "general":
                return Reading(self.companion.ask(q, p), None, "fixed", h)
            if arm == "native":
                return Reading(self._native(q, p), None, "fixed", h)
            score = None if direct else self.selector.measure(p.source)
            if score is not None and score > 0:
                return Reading(self.companion.ask(q, p), score, "scan", h)
            value = self._native(q, p)
            if value.stop == "rejected" and not direct:
                return Reading(self.companion.ask(q, p), score, "rejected", h)
            return Reading(value, score, "marks" if direct else "lines", h)
