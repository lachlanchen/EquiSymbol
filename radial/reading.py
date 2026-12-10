"""Answer a passage question with a frozen language model and a radial readout."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from research.chat_assets import CHECKPOINT, checksum

ARMS=("radial","fixed","lowrank","base")
RELEASE=Path(__file__).resolve().parents[1]/"models"/"passage-reader"


class Passage:
    """Occurrence and suffix evidence in the original, answer-blind passage."""
    def __init__(self, ids):
        self.next=[defaultdict(set) for _ in range(4)]
        for index,token in enumerate(ids):
            for depth in range(min(index,3)+1):
                self.next[depth][tuple(ids[index-depth:index])].add(token)

    def groups(self, history, size, stops, device):
        groups=torch.zeros(size,device=device,dtype=torch.long)
        for depth in range(min(len(history),3)+1):
            prefix=tuple(history[-depth:]) if depth else ()
            found=self.next[depth].get(prefix)
            if found: groups[list(found)]=depth+1
        groups[list(stops)]=5
        return groups


class Residual(nn.Module):
    def __init__(self,mode,width,size):
        super().__init__()
        self.mode=mode
        if mode=="lowrank":
            self.down=nn.Linear(width,1,bias=False)
            self.up=nn.Linear(1,size,bias=False)
            nn.init.zeros_(self.up.weight)
        else:
            self.proj=nn.Linear(width,6)
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)

    def forward(self,hidden):
        scores=self.up(self.down(hidden)) if self.mode=="lowrank" else self.proj(hidden)
        return 4*(scores/4).tanh()


class Reader:
    def __init__(self, checkpoint=CHECKPOINT, device="cpu"):
        self.device=torch.device(device)
        self.tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
        self.net=AutoModelForCausalLM.from_pretrained(checkpoint,dtype=torch.bfloat16,
                       local_files_only=True).eval().requires_grad_(False).to(self.device)
        self.width=self.net.config.hidden_size
        self.size=self.net.config.vocab_size
        eos=self.net.generation_config.eos_token_id
        self.stops=tuple(eos if isinstance(eos,list) else [eos])
        self.end=self.tokenizer.eos_token_id
        self.fixed=torch.arange(self.size,device=self.device)%5
        self.fixed[list(self.stops)]=5
        self.adapters={}

    def prompt(self,text,question):
        content="Answer the question with only the shortest exact span from the passage.\n\nPassage:\n"+text+"\n\nQuestion:\n"+question
        ids=self.tokenizer.apply_chat_template([{"role":"user","content":content}],
                     tokenize=True,add_generation_prompt=True,enable_thinking=False)
        return ids, Passage(self.tokenizer.encode(text,add_special_tokens=False))

    def restore(self, folder=RELEASE, modes=("radial",)):
        manifest=json.loads((folder/"fit.json").read_text())
        for mode in modes:
            if mode=="base": continue
            path=folder/(mode+".safetensors")
            if checksum(path)!=manifest["files"][path.name]: raise ValueError(path)
            head=Residual(mode,self.width,self.size).to(self.device).eval()
            head.load_state_dict(load_file(str(path)))
            self.adapters[mode]=head

    @torch.inference_mode()
    def answer(self,text,question,mode="radial",limit=24):
        prompt,passage=self.prompt(text,question)
        if len(prompt)>2048 or not 1<=limit<=128: raise ValueError("Input or completion limit exceeded")
        ids=torch.tensor([prompt],device=self.device)
        tokens=[]
        cache=None
        for _ in range(limit):
            state=self.net.model(input_ids=ids,past_key_values=cache,use_cache=True)
            cache=state.past_key_values
            h=state.last_hidden_state[0,-1]
            logits=self.net.lm_head(h).float()
            if mode!="base":
                correction=self.adapters[mode](h.float())
                if mode=="radial": correction=correction[passage.groups(tokens,self.size,self.stops,self.device)]
                if mode=="fixed": correction=correction[self.fixed]
                logits=logits+correction
            token=int(logits.argmax())
            if token in self.stops: break
            tokens.append(token)
            ids=torch.tensor([[token]],device=self.device)
        return dict(text=self.tokenizer.decode(tokens,skip_special_tokens=True),tokens=tokens,
                    stop="eos" if token in self.stops else "length")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passage",required=True)
    parser.add_argument("--question",required=True)
    parser.add_argument("--arm",choices=ARMS,default="radial")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--checkpoint",type=Path,default=CHECKPOINT)
    args=parser.parse_args()
    torch.set_num_threads(2)
    reader=Reader(args.checkpoint,args.device)
    reader.restore(modes=(args.arm,))
    print(json.dumps(reader.answer(args.passage,args.question,args.arm),ensure_ascii=False))


if __name__=="__main__":
    main()
