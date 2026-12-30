"""Three pinned single-request readers. No prompt contains the question transcription."""

from io import BytesIO
import os
import torch
from PIL import Image
from research.stream_camera import emit as vision
from research.printed_questions import prepare as codec, emit as gen
from . import study as s
from .study import c

INSTRUCTION = (
    "The first image shows a passage. The second image shows a question about it. "
    "Copy the shortest continuous passage fragment that exactly answers the question. "
    "Give only that fragment in the original language."
)
LIMIT = 96
assert LIMIT == gen.LIMIT


def resources(arm):
    if arm == "lines":
        return [
            *vision.delivery.release(),
            c.check(vision.ROOT / "reader.json", vision.p.ROOT),
            *[f"equisymbol/{m}.py" for m in vision.SOURCES],
            "radial/stream_folio.py",
            "equisymbol/paper_reader.py",
            s.OLD / "emit.py",
        ]
    assert arm in s.GEN
    return [
        "research/reading_field/study.py",
        "research/reading_field/fetch.py",
        "equisymbol/setup_reader.py",
    ]


def snapshot(proc, page, q):
    images = []
    for b in (page, q):
        with Image.open(BytesIO(b)) as f:
            images.append(f.convert("RGB"))
    turn = [
        dict(
            role="user",
            content=[
                dict(type="image"),
                dict(type="image"),
                dict(type="text", text=INSTRUCTION),
            ],
        )
    ]
    template = proc.apply_chat_template(
        turn, tokenize=False, add_generation_prompt=True
    )
    tensors = proc(text=[template], images=images, return_tensors="pt")
    assert len(tensors["image_grid_thw"]) == 2 and tensors["input_ids"].shape[0] == 1
    return template, tensors


def manifest(bundle):
    t, b = bundle
    return dict(
        prompt=c.digest(t),
        inputs={k: codec.digest(v) for k, v in b.items()},
        context=b["input_ids"][0].tolist(),
    )


def ledger(obj):
    """Count distinct resident module weights, including shared and unused optics."""
    seen = set()
    keys = set()
    modules = {}

    def visit(x, key):
        if id(x) in seen:
            return
        seen.add(id(x))
        if isinstance(x, torch.nn.Module):
            n = b = 0
            for p in x.parameters():
                k = (str(p.device), p.data_ptr(), p.numel())
                if k not in keys:
                    keys.add(k)
                    n += p.numel()
                    b += p.numel() * p.element_size()
            modules[key] = {"parameters": n, "bytes": b}
        elif hasattr(x, "__dict__") and type(x).__module__.startswith(
            ("equisymbol.", "radial.")
        ):
            for a, t in vars(x).items():
                visit(t, key + "." + a)
        elif isinstance(x, (list, tuple, dict)) and len(x) <= 64:
            for a, t in enumerate(x.values() if isinstance(x, dict) else x):
                visit(t, key + "." + str(a))

    visit(obj, "resident")
    return dict(
        modules=modules,
        parameters=sum(t["parameters"] for t in modules.values()),
        bytes=sum(t["bytes"] for t in modules.values()),
    )


class Lines:
    def __init__(self):
        self.core, self.reader = vision.native("cuda:0", True)
        self.info = ledger(self.reader)
        self.info.update(
            reader=vision.p.ROOT,
            camera=self.reader.sensor.release,
            head=sum(p.numel() for p in self.core.system.attention.scorer.parameters()),
            optics=sum(p.numel() for p in self.reader.sensor.network.parameters()),
        )
        assert self.info["parameters"] >= self.info["head"] + self.info["optics"]

    def ask(self, page, q):
        conversation = self.reader.open(page)
        answer = conversation.ask(q)
        original, surface = answer.output.packets()
        assert answer.turns == 1 and not answer.previous
        text = None if surface.unidentified else "".join(surface.characters)
        return dict(
            text=text,
            stop="complete",
            raw=c.digest(original.payload),
            reading=c.digest(surface.payload),
        ), (answer, conversation.last_picture)

    @staticmethod
    def trace(value, memo, add):
        answer, obs = memo
        rep = vision.packet(answer, add, obs)
        assert (
            value["raw"] == rep["original"]["sha"]
            and value["reading"] == rep["answer"]["sha"]
            and value["text"] == rep["answer"]["text"]
        )
        return rep


def location(arm):
    from research.reading_field.study import folder

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    return folder(arm)


class Generator:
    def __init__(self, arm):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        root, rev = location(arm)
        self.processor = AutoProcessor.from_pretrained(root, local_files_only=True)
        self.net = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                root,
                dtype=torch.bfloat16,
                local_files_only=True,
                attn_implementation="sdpa",
                use_safetensors=True,
            )
            .requires_grad_(False)
            .eval()
            .to("cuda:0")
        )
        self.stops = self.net.generation_config.eos_token_id
        assert (
            self.stops == [151645, 151643]
            and self.processor.tokenizer.eos_token_id in self.stops
        )
        self.info = ledger(self.net)
        self.info.update(
            checkpoint=rev,
            model_type=self.net.config.model_type,
            answers=LIMIT,
            stops=self.stops,
            instruction=INSTRUCTION,
            vision=sum(p.numel() for p in self.net.model.visual.parameters()),
        )
        assert (
            2e9 < self.info["parameters"] < 2.6e9
            if arm == "2b"
            else 7e9 < self.info["parameters"] < 10e9
        )

    def ask(self, page, q):
        packed = snapshot(self.processor, page, q)
        inputs = {k: v.to("cuda:0") for k, v in packed[1].items()}
        N = inputs["input_ids"].size(1)
        raw = self.net.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            max_new_tokens=LIMIT,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
        )
        suffix = raw[0, N:].tolist()
        text = gen.decode(self.processor, suffix, self.stops)
        return text, (packed, raw)

    @staticmethod
    def trace(value, memo, add):
        packed, raw = memo
        out = manifest(packed)
        assert raw[0].tolist() == out["context"] + value["ids"]
        return out
