"""Use one visual language backbone and independently fitted residuals for page evidence."""
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from radial.vision_chat import VisionChat
from research.chat_assets import checksum

SPECIALIST = Path("models/vision-chat/controls/grounded-pages.safetensors")
ACTIVE = Path("models/vision-chat/page-evidence.json")


@torch.inference_mode()
def state_feature(chat, inputs):
    # Read the last question state before any reply token exists.
    if inputs["input_ids"].shape[-1] > 4096:
        raise ValueError("Conversation exceeds the 4096-token serving budget")
    state=chat.model.model(**inputs,use_cache=False).last_hidden_state[0,-1].float()
    return torch.nn.functional.normalize(state,dim=0).cpu().numpy()


class EvidenceChat(VisionChat):
    def __init__(self,device,parent,configuration):
        super().__init__(device,parent)
        config=json.loads(configuration.read_text())
        if config["parent"]!=checksum(parent) or config["specialist"]!=checksum(SPECIALIST):
            raise ValueError("Evidence head belongs to different language weights")
        self.bundle=checksum(configuration)
        self.weights={"parent":config["parent"],"specialist":config["specialist"]}
        self.coefficients=np.asarray(config["coefficients"],dtype=np.float64)
        self.bias=float(config["bias"])
        self.threshold=float(config["threshold"])
        self.states={key:load_file(str(file),device=str(self.device)) for key,file in
                     (("parent",parent),("specialist",SPECIALIST))}
        self.active="parent"
        self.last_evidence=None

    @torch.inference_mode()
    def select(self,name):
        if name!=self.active:
            for key,p in self.trainable().items():
                p.copy_(self.states[name][key])
            self.active=name

    @torch.inference_mode()
    def route(self,turns,images):
        score=None
        choice="parent"
        if images:
            self.select("specialist")
            feature=state_feature(self,self.encode(turns,images))
            score=float(self.coefficients@feature.astype(np.float64)+self.bias)
            if score>=self.threshold:
                choice="specialist"
        self.select(choice)
        self.last_evidence=dict(bundle=self.bundle,selected=choice,adapter=self.weights[choice],score=score)
        return self.last_evidence

    @torch.inference_mode()
    def generate(self,turns,images=(),limit=160,pixels=False):
        self.route(turns,images)
        value=super().generate(turns,images,limit,pixels)
        return dict(**value,evidence=self.last_evidence.copy())
