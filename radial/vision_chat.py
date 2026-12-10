"""One image/text decoder with low-rank attention updates and a grouped token readout."""

from pathlib import Path
import base64
import io
import json

import numpy as np
from PIL import Image

import torch
from torch import nn
from safetensors.torch import load_file, save_file
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


BASE = Path(".local/multimodal/base")
PROMOTED = Path("models/vision-chat/adapter.safetensors")
RANK = 8
SLOTS = 64
BLOCKS = 8


class LowRankUpdate(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.down = nn.Linear(original.in_features, RANK, bias=False)
        self.up = nn.Linear(RANK, original.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        correction = self.up(self.down(x.float()))
        return self.original(x) + correction.to(x.dtype)


class SymbolReadout(nn.Module):
    """A low-rank correction shared by the group and slot of each token ID."""
    def __init__(self, original):
        super().__init__()
        self.original = original
        if original.out_features % SLOTS:
            raise ValueError("Vocabulary rows must divide into equal groups")
        self.down = nn.Linear(original.in_features, RANK, bias=False)
        self.group = nn.Linear(RANK, original.out_features // SLOTS, bias=False)
        self.slot = nn.Linear(RANK, SLOTS, bias=False)
        nn.init.zeros_(self.group.weight)
        nn.init.zeros_(self.slot.weight)

    def forward(self, x):
        base = self.original(x)
        h = self.down(x.float())
        shift = self.group(h).unsqueeze(-1) + self.slot(h).unsqueeze(-2)
        return (base.float() + shift.flatten(-2)).to(base.dtype)


class PicturedEmbedding(nn.Module):
    def __init__(self, original, codes):
        super().__init__()
        self.original = original
        self.register_buffer("codes", codes, persistent=False)
        self.visual = nn.Linear(codes.shape[-1], original.embedding_dim, bias=False)
        nn.init.zeros_(self.visual.weight)
        self.enabled = True

    @property
    def weight(self):
        return self.original.weight

    def forward(self, ids):
        base = self.original(ids)
        if not self.enabled:
            return base
        return base + self.visual(self.codes[ids].float()).to(base.dtype)


class PicturedReadout(SymbolReadout):
    def __init__(self, original, codes):
        super().__init__(original)
        self.register_buffer("shape_codes", codes, persistent=False)
        self.motor = nn.Sequential(nn.Linear(original.in_features,128),nn.GELU(),nn.Linear(128,512))
        self.gain = nn.Parameter(torch.zeros(()))
        self.enabled = True
        self.capture = False
        self.frames = []
        self.last_ink = None

    def forward(self, x):
        logits = super().forward(x)
        self.last_ink = self.motor(x.float()).unflatten(-1,(16,32))
        if self.capture:
            self.frames.append(self.last_ink[0,-1].detach().sigmoid().mul(255).round().byte().cpu().numpy())
        if not self.enabled:
            return logits
        query = self.last_ink.unflatten(-2,(4,4)).unflatten(-1,(8,4)).mean((-3,-1)).flatten(-2)
        optical = torch.nn.functional.linear(query.to(self.shape_codes.dtype),self.shape_codes)
        return (logits.float() + self.gain * optical.float() / (32 ** .5)).to(logits.dtype)


class VisionChat:
    def __init__(self, device="cpu", adapter=None, base=BASE):
        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(base, local_files_only=True)
        # Both limits are areas; one merged visual token covers 32 x 32 pixels.
        self.processor.image_processor.size = {"shortest_edge": 4 * 1024, "longest_edge": 384 * 1024}
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            base, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        self.model.requires_grad_(False)
        for layer in self.model.model.language_model.layers[-BLOCKS:]:
            for name in ("q_proj", "v_proj"):
                setattr(layer.self_attn, name, LowRankUpdate(getattr(layer.self_attn, name)))
        from research.chat_assets import checksum
        atlas_path = Path("models/vision-chat/alphabet.npz")
        receipt = json.loads(atlas_path.with_suffix(".json").read_text())
        if checksum(atlas_path) != receipt["atlas"]:
            raise ValueError("Physical token alphabet changed")
        with np.load(atlas_path, allow_pickle=False) as bundle:
            self.tiles = torch.from_numpy(bundle["tiles"]).to(self.device)
        codes = self.tiles.reshape(-1,4,4,8,4).float().mean((2,4)).flatten(1).div_(255).to(torch.bfloat16)
        self.model.model.language_model.embed_tokens = PicturedEmbedding(self.model.get_input_embeddings(),codes)
        self.model.lm_head = PicturedReadout(self.model.lm_head,codes)
        self.last_pixel_loss = None
        self.model.to(self.device).eval()
        if adapter is not None:
            self.restore(adapter)

    def use_shapes(self, enabled):
        self.model.get_input_embeddings().enabled = enabled
        self.model.lm_head.enabled = enabled

    def trainable(self):
        return {k: v for k, v in self.model.named_parameters() if v.requires_grad}

    def restore(self, path):
        values = load_file(str(path))
        expected = self.trainable()
        if set(expected) != set(values):
            raise ValueError("Adapter keys disagree with the architecture")
        with torch.no_grad():
            for name, value in values.items():
                p = expected[name]
                if value.shape != p.shape:
                    raise ValueError(f"Adapter shape differs at {name}")
                p.copy_(value)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        save_file({k: v.detach().cpu().contiguous() for k, v in self.trainable().items()}, str(temp))
        temp.replace(path)

    def encode(self, turns, images=()):
        if not turns or turns[-1]["role"] != "user":
            raise ValueError("The final turn must be a user message")
        rendered = self.processor.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)
        encoded = self.processor(text=[rendered], images=list(images) or None, return_tensors="pt")
        return encoded.to(self.device)

    def inputs(self, prompt, image=None):
        content = []
        if image is not None:
            content.append({"type": "image"})
        content.append({"type": "text", "text": prompt})
        return self.encode([{"role": "user", "content": content}], [] if image is None else [image])

    def loss(self, prompt, image, answer):
        inputs = self.inputs(prompt, image)
        ids = inputs["input_ids"]
        if ids.shape[-1] > 1536:
            return None
        tok = self.processor.tokenizer
        answer_ids = (tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id])[:384]
        target = torch.tensor([answer_ids], device=self.device)
        # Only project states whose next token is supervised; never allocate the
        # 151936-way output at visual or question positions during fitting.
        inputs["input_ids"] = torch.cat([ids, target[:, :-1]], dim=1)
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        logits = self.model(**inputs, use_cache=False, logits_to_keep=target.shape[1]).logits.float()
        truth = self.tiles[target[0]].float()/255
        visible = truth.flatten(1).sum(-1)>0
        estimate = self.model.lm_head.last_ink[0]
        # The next token has not yet been selected at these states. No shape from
        # the target enters the prediction; the original pixels supervise the loss.
        self.last_pixel_loss = nn.functional.binary_cross_entropy_with_logits(
            estimate[visible],truth[visible],pos_weight=logits.new_tensor(3.0)
        ) if visible.any() else estimate.sum()*0
        self.last_raster_counts = tuple(int(x) for x in (
            ((estimate.detach()[visible]>0)&(truth[visible]>=.5)).sum(),
            ((estimate.detach()[visible]>0)|(truth[visible]>=.5)).sum(),visible.sum()))
        return nn.functional.cross_entropy(logits[0], target[0]), len(answer_ids)

    @torch.inference_mode()
    def generate(self, turns, images=(), limit=160, pixels=False):
        inputs = self.encode(turns, images)
        if inputs["input_ids"].shape[-1] > 4096:
            raise ValueError("Conversation exceeds the 4096-token serving budget")
        if not 1 <= limit <= 512:
            raise ValueError("Reply limit must be between 1 and 512 tokens")
        head = self.model.lm_head
        head.frames = []
        head.capture = pixels
        try:
            out = self.model.generate(**inputs, do_sample=False, max_new_tokens=limit)
        finally:
            head.capture = False
        ids = out[0, inputs["input_ids"].shape[1]:].tolist()
        tok = self.processor.tokenizer
        extra={}
        if pixels and head.frames:
            if len(head.frames) != len(ids):
                raise RuntimeError("One native raster is required per generated decision")
            width=min(24,len(ids))
            canvas=Image.new("L",(32*width,16*((len(ids)+width-1)//width)),255)
            for i,frame in enumerate(head.frames):
                canvas.paste(Image.fromarray(255-frame),(32*(i%width),16*(i//width)))
            buf=io.BytesIO()
            canvas.save(buf,format="PNG")
            extra["predicted_ink_png"]=base64.b64encode(buf.getvalue()).decode("ascii")
        head.frames=[]
        stops = self.model.generation_config.eos_token_id
        stops = {stops} if isinstance(stops,int) else set(stops)
        return {**extra,"text": tok.decode(ids, skip_special_tokens=True), "ids": ids,
                "stop": "eos" if ids and ids[-1] in stops else "limit",
                "input_tokens": inputs["input_ids"].shape[1]}

    def answer(self, prompt, image=None, limit=160):
        content = ([{"type": "image"}] if image is not None else []) + [{"type": "text", "text": prompt}]
        return self.generate([{"role": "user", "content": content}], [] if image is None else [image], limit)
