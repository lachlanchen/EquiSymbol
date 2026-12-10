"""General chat through an exact group-then-slot form of the pretrained readout."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from .reading import Reader
from research.chat_assets import CHECKPOINT,checksum,WEIGHTS


def hierarchical_log_probs(logits, width=64):
    if width<1 or logits.shape[-1]<1:raise ValueError("Positive group width and vocabulary required")
    n=logits.shape[-1]
    groups=F.pad(logits,(0,(-n)%width),value=-torch.inf).unflatten(-1,(-1,width))
    group_logits=groups.logsumexp(-1)
    root=group_logits.log_softmax(-1)
    leaves=root.unsqueeze(-1)+groups-group_logits.unsqueeze(-1)
    return leaves.flatten(-2)[...,:n]


@torch.inference_mode()
def complete_messages(reader,messages,route="hierarchical",limit=96):
    if not 1<=limit<=256:raise ValueError("Generation limit must be 1..256")
    tokens=reader.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False)
    if len(tokens)>2048:raise ValueError("Prompt exceeds 2048 tokens")
    ids=torch.tensor([tokens],device=reader.device)
    cache=None
    output=[]
    for _ in range(limit):
        state=reader.net.model(ids,past_key_values=cache,use_cache=True)
        cache=state.past_key_values
        logits=reader.net.lm_head(state.last_hidden_state[0,-1]).double()
        lp=hierarchical_log_probs(logits) if route=="hierarchical" else logits.log_softmax(-1)
        symbol=int(lp.argmax())
        if symbol in reader.stops:break
        output.append(symbol)
        ids=torch.tensor([[symbol]],device=reader.device)
    return dict(text=reader.tokenizer.decode(output,skip_special_tokens=True),ids=output,stop="eos" if symbol in reader.stops else "length")


def complete(reader,prompt,route="hierarchical",limit=96):
    return complete_messages(reader,[{"role":"user","content":prompt}],route,limit)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--route",choices=("hierarchical","flat"),default="hierarchical")
    parser.add_argument("--max-tokens",type=int,default=96)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--checkpoint",type=Path,default=CHECKPOINT)
    args=parser.parse_args()
    if checksum(args.checkpoint/"model.safetensors")!=WEIGHTS:raise ValueError("Incorrect base weights")
    torch.set_num_threads(2)
    print(json.dumps(complete(Reader(args.checkpoint,args.device),args.prompt,args.route,args.max_tokens),ensure_ascii=False))
