"""A standalone, compact bilingual decoder with visible glyph features and finite symbol exits."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer

from radial.factored_minimind import FactoredMiniMind
from research.chat_assets import checksum

PARENT=Path("models/minimind-factored")
RELEASE=Path("models/compact-general")
FONT=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
SLOTS=64


def paint(tok):
    from fontTools.ttLib import TTFont
    font=ImageFont.truetype(str(FONT),24,index=2)
    with TTFont(FONT,fontNumber=2) as face:
        mapped=set(face.getBestCmap())
    bank=np.zeros((len(tok),128),np.uint8)
    for i in range(len(tok)):
        word=tok.decode([i],clean_up_tokenization_spaces=False).strip()
        if i in tok.all_special_ids or not word or "\ufffd" in word or any(ord(c) not in mapped for c in word):
            continue
        x,y,r,b=font.getbbox(word)
        if b<=y or r<=x:continue
        tile=Image.new("L",(r-x,b-y),0)
        ImageDraw.Draw(tile).text((-x,-y),word,font=font,fill=255)
        tile.thumbnail((16,8),Image.Resampling.LANCZOS)
        canvas=Image.new("L",(16,8),0)
        canvas.paste(tile,((16-tile.width)//2,(8-tile.height)//2))
        bank[i]=np.asarray(canvas).ravel()
    return torch.from_numpy(bank)


class CompactGeneral(FactoredMiniMind):
    def __init__(self):
        super().__init__()
        self.visual=nn.Linear(128,128,bias=False)
        self.exit_delta=nn.Linear(128,100,bias=False)
        self.slot_delta=nn.Linear(128,64,bias=False)
        for layer in (self.visual,self.exit_delta,self.slot_delta):
            nn.init.zeros_(layer.weight)
        self.register_buffer("ink",torch.zeros(6400,128,dtype=torch.uint8))

    def latent(self,ids,visual=True):
        codes=self.vocab(ids)
        if visual:
            codes=codes+self.visual(self.ink[ids].float()/255.)
        x=self.expand(codes)
        phase=torch.outer(torch.arange(ids.shape[1],device=ids.device),self.frequency).repeat(1,2)[:,None,:]
        cos,sin=phase.cos(),phase.sin()
        for layer in self.layers:
            x=layer(x,cos,sin)
        return self.norm(x)@self.expand.weight

    def parts(self,h):
        base=F.linear(h,self.vocab.weight).float().unflatten(-1,(100,64))
        return base.logsumexp(-1)+self.exit_delta(h).float(),base+self.slot_delta(h).float().unsqueeze(-2)

    def losses(self,ids,labels,visual=True):
        keep=labels>=0
        h=self.latent(ids,visual)[keep]
        y=labels[keep]
        g,s=self.parts(h)
        conditional=s[torch.arange(len(y),device=y.device),y//SLOTS]
        return F.cross_entropy(g,y//SLOTS,reduction="none")+F.cross_entropy(conditional,y%SLOTS,reduction="none")

    @classmethod
    def initial(cls):
        base,tok=FactoredMiniMind.load(PARENT)
        model=cls()
        missing,unexpected=model.load_state_dict(base.state_dict(),strict=False)
        assert set(missing)=={"ink","visual.weight","exit_delta.weight","slot_delta.weight"} and not unexpected
        model.ink.copy_(paint(tok))
        return model,tok

    @classmethod
    def load(cls,folder=RELEASE):
        receipt=json.loads((folder/"release.json").read_text())
        for f,d in receipt["files"].items():
            if checksum(folder/f)!=d:raise ValueError(f"Wrong release asset {f}")
        model=cls()
        model.load_state_dict(load_file(str(folder/"model.safetensors")))
        return model.eval(),AutoTokenizer.from_pretrained(folder,local_files_only=True)

    @torch.inference_mode()
    def chat(self,tok,messages,limit=160):
        if not 1<=limit<=512:raise ValueError("Output limit must be 1–512")
        if not messages or messages[-1]["role"]!="user" or any(m["role"]!=("user" if i%2==0 else "assistant") for i,m in enumerate(messages)):
            raise ValueError("Alternate user and assistant turns, ending with the user")
        prompt=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,open_thinking=False)
        ids=prompt[-512:]
        output=[];trace=[]
        for _ in range(limit):
            x=torch.tensor([ids[-512:]],device=self.vocab.weight.device)
            h=self.latent(x)[:,-1]
            root,slot=self.parts(h)
            root=root.log_softmax(-1);slot=slot.log_softmax(-1)
            leaf=int((root[:,:,None]+slot).reshape(-1).argmax())
            trace.append([leaf,float(root[0,leaf//SLOTS]),float(slot[0,leaf//SLOTS,leaf%SLOTS])])
            if leaf==tok.eos_token_id:break
            output.append(leaf);ids.append(leaf)
        return dict(text=tok.decode(output,skip_special_tokens=False,clean_up_tokenization_spaces=False),
                    ids=output,trace=trace,stop="eos" if leaf==tok.eos_token_id else "limit",
                    prompt_tokens=len(prompt),truncated=len(prompt)>512)
