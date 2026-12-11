"""Select document and historical reading weights on a shared vision-language decoder."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from radial.vision_chat import BLOCKS, LowRankUpdate, PicturedEmbedding, PicturedReadout, VisionChat
from radial.visual_strength import AdaptiveBridgeChat, layout

CHARACTER = ContextVar("character_formation", default=False)
DIM = 4096


def fragments(text):
    s = "".join(unicodedata.normalize("NFKC", text).casefold().split())
    vector = np.zeros(DIM)
    for n in (1,2,3):
        for j in range(len(s)-n+1):
            h = hashlib.blake2s(s[j:j+n].encode(),digest_size=4).digest()
            vector[int.from_bytes(h,"little") % DIM] += 1
    vector = np.log1p(vector)
    return vector / max(1., np.linalg.norm(vector))


class DomainChoice:
    def __init__(self, state):
        self.laws = {key:(np.asarray(value["weights"]),value["bias"]) for key,value in state.items()}

    def margin(self, key, x):
        w,b = self.laws[key]
        return float(w@x + b)

    def choose(self, turns, images):
        if not images:
            return False
        text = " ".join(t["text"] for t in turns[-1]["content"] if t["type"]=="text")
        return self.margin("intent",fragments(text))>0 and all(self.margin("layout",layout(im))>0 for im in images)


def load_choice(path):
    state = json.loads(Path(path).read_bytes())
    if "terms" in state:
        from radial.formation_intent import FormationChoice
        return FormationChoice(state)
    return DomainChoice(state)


class Switch(nn.Module):
    def __init__(self, document, character):
        super().__init__()
        self.document = document
        self.character = character

    @property
    def weight(self):
        return self.document.weight

    def forward(self, *args, **kwargs):
        selected = self.character if CHARACTER.get() else self.document
        return selected(*args, **kwargs)


class InkSwitch(Switch):
    def __init__(self, document, character):
        super().__init__(document, character)
        self.capture = False
        self.frames = []

    def forward(self, hidden):
        head = self.character if CHARACTER.get() else self.document
        head.capture = self.capture
        head.frames = self.frames
        return head(hidden)


class CharacterDocumentChat(AdaptiveBridgeChat):
    def __init__(self, device, checkpoint, gate_path, specialist_path, choice_path):
        super().__init__(device,checkpoint,gate_path)
        self.choice = load_choice(choice_path)
        weights = load_file(str(specialist_path))
        def specialist(module, prefix):
            for name,p in module.named_parameters():
                if p.requires_grad:
                    with torch.no_grad():
                        p.copy_(weights.pop(prefix+"."+name))
            return module.to(self.device)

        language = self.model.model.language_model
        first = len(language.layers)-BLOCKS
        for i,layer in enumerate(language.layers[first:],first):
            for name in ("q_proj","v_proj"):
                base = getattr(layer.self_attn,name)
                task = specialist(LowRankUpdate(base),f"model.language_model.layers.{i}.self_attn.{name}")
                setattr(layer.self_attn,name,Switch(base,task))
        codes = self.tiles.reshape(-1,4,4,8,4).float().mean((2,4)).flatten(1).div_(255).to(torch.bfloat16)
        base = language.embed_tokens
        language.embed_tokens = Switch(base,specialist(PicturedEmbedding(base,codes),"model.language_model.embed_tokens"))
        document = self.model.lm_head
        self.model.lm_head = InkSwitch(document,specialist(PicturedReadout(document.original,codes),"lm_head"))
        if weights:
            raise ValueError("Unconsumed character parameters")
        vision = self.model.model.visual
        for merger in (vision.merger,*vision.deepstack_merger_list):
            learned = merger.linear_fc2
            merger.linear_fc2 = Switch(learned,learned.original)
        self.model.eval()

    @staticmethod
    @contextmanager
    def character_scope(enabled):
        token = CHARACTER.set(enabled)
        try:
            yield
        finally:
            CHARACTER.reset(token)

    def generate(self, turns, images=(), limit=160, pixels=False):
        enabled = self.choice.choose(turns,images)
        with self.character_scope(enabled):
            if enabled:
                output = VisionChat.generate(self,turns,images,limit,pixels)
            else:
                output = super().generate(turns,images,limit,pixels)
        output["reading_mode"] = "character_formation" if enabled else ("document" if images else "text")
        return output
