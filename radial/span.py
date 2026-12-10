"""Select a source span using normalized start and conditional length laws."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from .reading import Reader
from research.chat_assets import checksum

WIDTH=24
RELEASE=Path(__file__).resolve().parents[1]/"models"/"radial-span"


def encode(tok,passage,question):
    source=tok(passage,add_special_tokens=False,return_offsets_mapping=True)
    lead=tok.encode("Question: "+question+"\nPassage:\n",add_special_tokens=False)
    after=tok.encode("\nAnswer:",add_special_tokens=False)
    if not source.input_ids: raise ValueError("Empty passage")
    return lead+source.input_ids+after,len(lead),source.offset_mapping


class SpanHead(nn.Module):
    def __init__(self,width,mode):
        super().__init__()
        self.mode=mode
        self.keys=nn.Linear(width,64)
        self.question=nn.Linear(width,64,bias=False)
        self.start=nn.Linear(64,1)
        self.end=nn.Linear(64,1)
        if mode!="independent":
            self.left=nn.Linear(64,8,bias=False)
            self.right=nn.Linear(64,8,bias=False)
            self.length=nn.Parameter(torch.zeros(WIDTH))

    def forward(self,states,query,lengths):
        features=(self.keys(states.float())+self.question(query.float())[:,None,:]).tanh()
        a=self.start(features).squeeze(-1)
        b=self.end(features).squeeze(-1)
        n=a.shape[1]
        pos=torch.arange(n,device=a.device)
        possible=pos[None,:]<lengths[:,None]
        a=a.masked_fill(~possible,-torch.inf)
        b=b.masked_fill(~possible,-torch.inf)
        stop=pos[:,None]+torch.arange(WIDTH,device=a.device)
        valid=stop[None,:,:]<lengths[:,None,None]
        j=stop.clamp_max(n-1)
        z=b[:,j]
        if self.mode=="independent":
            joint=a.log_softmax(1)[:,:,None]+b.log_softmax(1)[:,j]
            return joint.masked_fill(~valid,-torch.inf),a,b
        interaction=(self.left(features)[:,:,None,:]*self.right(features)[:,j,:]).sum(-1)/(8**.5)
        z=(z+interaction+self.length).masked_fill(~valid,-torch.inf)
        if self.mode=="radial":
            # Padded starts have no legal ends; remove them before normalization.
            conditional=z.masked_fill(~possible[:,:,None],0.).log_softmax(-1)
            logp=a.log_softmax(1)[:,:,None]+conditional
        else:
            joint=a[:,:,None]+z
            logp=joint-joint.flatten(1).logsumexp(1)[:,None,None]
        return logp,a,b


@torch.no_grad()
def feature_batch(net,rows):
    encoded=[encode(net.tokenizer,r["passage"],r["question"]) for r in rows]
    lengths=[len(ids) for ids,_,_ in encoded]
    ids=torch.full((len(rows),max(lengths)),net.end,device=net.device)
    valid=torch.zeros_like(ids)
    for i,(tokens,_,_) in enumerate(encoded):
        ids[i,:len(tokens)]=torch.tensor(tokens,device=net.device)
        valid[i,:len(tokens)]=1
    hidden=net.net.model(ids,attention_mask=valid,use_cache=False).last_hidden_state
    return [(hidden[i,lead:lead+len(offsets)].clone(),hidden[i,len(tokens)-1].clone(),offsets)
            for i,(tokens,lead,offsets) in enumerate(encoded)]


def batch_features(features,idx):
    items=[features[i] for i in idx]
    states=torch.nn.utils.rnn.pad_sequence([r[0] for r in items],batch_first=True)
    return states,torch.stack([r[1] for r in items]),torch.tensor([len(r[0]) for r in items],device=states.device)


def extract(text,offsets,choice):
    start,distance=divmod(choice,WIDTH)
    return text[offsets[start][0]:offsets[start+distance][1]].strip()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--passage",required=True);p.add_argument("--question",required=True)
    p.add_argument("--arm",choices=("radial","global","independent"),default="radial")
    p.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    args=p.parse_args()
    torch.set_num_threads(2)
    net=Reader(device=args.device)
    inputs,_,offsets=encode(net.tokenizer,args.passage,args.question)
    if len(inputs)>768:raise ValueError("Prompt exceeds 768 tokens")
    head=SpanHead(net.width,args.arm).to(net.device).eval()
    path=RELEASE/(args.arm+".safetensors")
    if checksum(path)!=json.loads((RELEASE/"fit.json").read_text())["files"][path.name]:raise ValueError(path)
    head.load_state_dict(load_file(str(path)))
    with torch.inference_mode():
        features=feature_batch(net,[dict(passage=args.passage,question=args.question)])
        law,*_=head(*batch_features(features,[0]))
        print(json.dumps(dict(answer=extract(args.passage,offsets,int(law.argmax())),arm=args.arm),ensure_ascii=False))


if __name__=="__main__":main()
