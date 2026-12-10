"""Standalone low-rank MiniMind-3 dialogue model, with a tied vocabulary factor."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer


class Factor(nn.Module):
    def __init__(self,ins,outs,rank):
        super().__init__()
        self.right=nn.Linear(ins,rank,bias=False)
        self.left=nn.Linear(rank,outs,bias=False)

    def forward(self,x):
        return self.left(self.right(x))


def rotary(x,cos,sin):
    a,b=x.chunk(2,dim=-1)
    return (x*cos+torch.cat((-b,a),dim=-1)*sin).to(x.dtype)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm=nn.RMSNorm(768,eps=1e-6)
        self.post_attention_layernorm=nn.RMSNorm(768,eps=1e-6)
        self.q_norm=nn.RMSNorm(96,eps=1e-6)
        self.k_norm=nn.RMSNorm(96,eps=1e-6)
        self.q_proj=Factor(768,768,64)
        self.k_proj=Factor(768,384,64)
        self.v_proj=Factor(768,384,64)
        self.o_proj=Factor(768,768,64)
        self.up_proj=Factor(768,2432,32)
        self.gate_proj=Factor(768,2432,32)
        self.down_proj=Factor(2432,768,32)

    def forward(self,x,cos,sin):
        b,t,_=x.shape
        h=self.input_layernorm(x)
        q=rotary(self.q_norm(self.q_proj(h).view(b,t,8,96)),cos,sin).transpose(1,2)
        k=rotary(self.k_norm(self.k_proj(h).view(b,t,4,96)),cos,sin).repeat_interleave(2,dim=2).transpose(1,2)
        v=self.v_proj(h).view(b,t,4,96).repeat_interleave(2,dim=2).transpose(1,2)
        a=F.scaled_dot_product_attention(q.to(v.dtype),k.to(v.dtype),v,is_causal=True)
        x=x+self.o_proj(a.transpose(1,2).reshape(b,t,768))
        h=self.post_attention_layernorm(x)
        return x+self.down_proj(F.silu(self.gate_proj(h))*self.up_proj(h))


class FactoredMiniMind(nn.Module):
    def __init__(self):
        super().__init__()
        self.vocab=nn.Embedding(6400,128)
        self.expand=nn.Linear(128,768,bias=False)
        self.layers=nn.ModuleList([Layer() for _ in range(8)])
        self.norm=nn.RMSNorm(768,eps=1e-6)
        self.register_buffer("frequency",1/(1e6**(torch.arange(0,96,2).float()/96)),persistent=False)

    def forward(self,ids):
        x=self.expand(self.vocab(ids))
        phase=torch.outer(torch.arange(ids.shape[1],device=ids.device),self.frequency).repeat(1,2)[:,None,:]
        cos,sin=phase.cos(),phase.sin()
        for layer in self.layers:
            x=layer(x,cos,sin)
        return F.linear(self.norm(x)@self.expand.weight,self.vocab.weight)

    @classmethod
    def load(cls,folder):
        folder=Path(folder)
        rec=json.loads((folder/"release.json").read_text())
        for f,d in rec["files"].items():
            if hashlib.sha256((folder/f).read_bytes()).hexdigest()!=d:
                raise ValueError(f"Checkpoint file mismatch: {f}")
        model=cls()
        model.load_state_dict(load_file(str(folder/"model.safetensors")),strict=True)
        if sum(p.numel() for p in model.parameters())!=rec["parameters"]:
            raise ValueError("Parameter count mismatch")
        return model.eval(),AutoTokenizer.from_pretrained(folder,local_files_only=True)


@torch.inference_mode()
def complete_messages(model,tok,messages,limit,teacher=False):
    text=tok.apply_chat_template(messages,tokenize=False,
                                 add_generation_prompt=True,open_thinking=False)
    encoded=tok.encode(text,add_special_tokens=False)
    prefix=encoded[-256:]
    ids=prefix.copy()
    device=next(model.parameters()).device
    stop="limit"
    for _ in range(limit):
        x=torch.tensor([ids],device=device)
        logits=model(x,use_cache=False,logits_to_keep=1).logits if teacher else model(x)
        token=int(logits[0,-1].argmax())
        if token==tok.eos_token_id:
            stop="eos"
            break
        ids.append(token)
    output=ids[len(prefix):]
    return dict(text=tok.decode(output,clean_up_tokenization_spaces=False),tokens=len(output),stop=stop,
                prompt_tokens=len(encoded),truncated=len(encoded)>len(prefix))


def reply(model,tok,prompt,limit,teacher=False):
    result=complete_messages(model,tok,[{"role":"user","content":prompt}],limit,teacher)
    return result["text"],result["stop"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument("--model",type=Path,default=Path("models/minimind-factored"))
    p.add_argument("--max-tokens",type=int,default=96)
    a=p.parse_args()
    if not 1<=a.max_tokens<=512: p.error("Choose 1 to 512 new tokens")
    torch.set_num_threads(2)
    model,tok=FactoredMiniMind.load(a.model)
    print(reply(model,tok,a.prompt,a.max_tokens)[0])


if __name__=="__main__":
    main()
