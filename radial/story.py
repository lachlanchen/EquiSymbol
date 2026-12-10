"""A finite radial language model for scratch pretraining and CPU story generation."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from radial.block import Block
from research.story.data import BOUNDARY, SIZE, Codec

WIDTH, HEADS, DEPTH, CONTEXT, RANK = 384, 6, 8, 256, 64


class StoryLM(nn.Module):
    def __init__(self, layout, arm="radial"):
        super().__init__()
        self.arm = arm
        self.pos = nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.Sequential(*(Block(WIDTH, HEADS) for _ in range(DEPTH)))
        self.norm = nn.LayerNorm(WIDTH)
        self.register_buffer("layout",torch.as_tensor(layout,dtype=torch.long),persistent=False)
        self.register_buffer("address",self.layout.argsort(),persistent=False)
        if arm == "flat":
            self.embedding = nn.Embedding(SIZE, WIDTH)
        elif arm == "radial":
            self.root = nn.Embedding(256, WIDTH)
            self.code = nn.Parameter(torch.empty(256,32,RANK))
            self.slot = nn.Parameter(torch.empty(32,RANK))
            self.proj = nn.Linear(RANK,WIDTH,bias=False)
            self.root_bias = nn.Parameter(torch.zeros(256))
            self.local_bias = nn.Parameter(torch.zeros(256,32))
            nn.init.normal_(self.code,std=.05)
            nn.init.normal_(self.slot,std=.015)
            nn.init.normal_(self.proj.weight,std=.05)
        else:
            raise ValueError("Unexpected head")
        for m in self.modules():
            if isinstance(m,nn.Embedding):
                nn.init.normal_(m.weight,std=.02)

    def hidden(self,ids):
        if self.arm=="flat":
            x=self.embedding(ids)
        else:
            addresses=self.address[ids]
            groups,slots=addresses//32,addresses%32
            x=self.root(groups)+self.proj(self.code[groups,slots]+self.slot[slots])
        return self.norm(self.blocks(x+self.pos(torch.arange(ids.shape[1],device=ids.device))))

    def losses(self,ids,targets):
        x=self.hidden(ids)
        if self.arm=="flat":
            pred=F.linear(x,self.embedding.weight)
            return F.cross_entropy(pred.flatten(0,1).float(),targets.flatten(),reduction="none").reshape_as(targets)
        addr=self.address[targets]
        g,s=addr//32,addr%32
        roots=F.linear(x,self.root.weight,self.root_bias)
        q=x@self.proj.weight
        term=(self.code[g] @ q.unsqueeze(-1)).squeeze(-1)
        local=term+F.linear(q,self.slot)+self.local_bias[g]
        return (F.cross_entropy(roots.flatten(0,1).float(),g.flatten(),reduction="none")+
                F.cross_entropy(local.flatten(0,1).float(),s.flatten(),reduction="none")).reshape_as(targets)

    def next_logp(self,ids):
        x=self.hidden(ids)[:,-1,:]
        if self.arm=="flat":
            return F.linear(x,self.embedding.weight).float().log_softmax(-1)
        q=x@self.proj.weight
        local=torch.einsum("br,gsr->bgs",q,self.code+self.slot)+self.local_bias
        root=F.linear(x,self.root.weight,self.root_bias).float().log_softmax(-1)
        return (root.unsqueeze(-1)+local.float().log_softmax(-1)).flatten(1)[:,self.address]


@torch.inference_mode()
def generate(model,codec,prompt,seed=23,limit=100,temperature=.8):
    device=next(model.parameters()).device
    history=[BOUNDARY,*codec.encode(prompt)]
    gen=torch.Generator(device=device).manual_seed(seed)
    emitted=[]
    for _ in range(limit):
        x=torch.tensor([history[-CONTEXT:]],device=device)
        logp=model.next_logp(x)[0]
        scores,tokens=logp.topk(40)
        idx=torch.multinomial((scores/temperature).softmax(0),1,generator=gen)
        token=int(tokens[idx])
        if token==BOUNDARY:
            break
        history.append(token)
        emitted.append(token)
    return dict(text=codec.decode(emitted),ids=emitted,stop="eos" if token==BOUNDARY else "limit")


if __name__=="__main__":
    import argparse
    from research.chat_assets import checksum
    p=argparse.ArgumentParser()
    p.add_argument("prompt")
    p.add_argument("--seed",type=int,default=23)
    p.add_argument("--model",type=Path,default=Path("docs/model"))
    args=p.parse_args()
    manifest=json.loads((args.model/"release.json").read_text())
    for k,v in manifest["files"].items():
        if checksum(args.model/k)!=v:raise ValueError(k)
    assets=json.loads((args.model/"codec.json").read_text())
    torch.set_num_threads(2)
    m=StoryLM(assets["layout"]).eval()
    m.load_state_dict(load_file(str(args.model/"story.safetensors")))
    print(generate(m,Codec(assets["words"]),args.prompt,args.seed)["text"])
