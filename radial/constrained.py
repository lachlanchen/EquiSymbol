"""Greedy language-model decoding over continuations of actual passage spans."""
import argparse
import json
import torch
from .reading import Reader,Passage


def messages(passage,question):
    def user(p,q):return {"role":"user","content":"Copy only the words that answer the question.\nPassage: "+p+"\nQuestion: "+q}
    return [user("Nora stored the tickets in a copper box.","What held the tickets?"),
            {"role":"assistant","content":"a copper box"},
            user("The harbor opened in 1973 and expanded in 1998.","When did the harbor expand?"),
            {"role":"assistant","content":"1998"},user(passage,question)]


@torch.inference_mode()
def answer(reader,passage,question,mode="radial"):
    tok=reader.tokenizer
    enc=tok(passage,add_special_tokens=False,return_offsets_mapping=True)
    src=enc.input_ids
    if not src:raise ValueError("Empty passage")
    full=tok.apply_chat_template(messages(passage,question),tokenize=True,add_generation_prompt=True,enable_thinking=False)
    if len(full)>2048:raise ValueError("Input exceeds 2048 tokens")
    x=torch.tensor([full],device=reader.device)
    sets=Passage(src)
    first={}
    for i,t in enumerate(src):
        first.setdefault(t,set()).add(i)
        surface=tok.decode([t])
        trimmed=surface.lstrip()
        if trimmed and trimmed!=surface:
            alias=tok.encode(trimmed,add_special_tokens=False)
            if len(alias)==1:first.setdefault(alias[0],set()).add(i)
    tokens=[]
    starts=[]
    valid=None
    cache=None
    unrestricted=mode=="free"
    for step in range(25):
        if step==24:break
        state=reader.net.model(x,past_key_values=cache,use_cache=True)
        cache=state.past_key_values
        hidden=state.last_hidden_state[0,-1]
        logits=reader.net.lm_head(hidden).float()
        if mode not in ("free","base"):
            d=reader.adapters[mode](hidden.float())
            if mode=="radial":d=d[sets.groups(tokens,reader.size,reader.stops,reader.device)]
            elif mode=="fixed":d=d[reader.fixed]
            logits+=d
        if unrestricted:
            token=int(logits.argmax())
        else:
            options=set(first) if not step else {src[i+step] for i in starts if i+step<len(src)}
            if valid is not None: options.update(reader.stops)
            if not options:break
            permitted=torch.tensor(sorted(options),device=reader.device)
            token=int(permitted[logits[permitted].argmax()])
        if token in reader.stops:
            return dict(text=tok.decode(tokens) if unrestricted else valid,tokens=tokens,stop="eos")
        tokens.append(token)
        x=torch.tensor([[token]],device=reader.device)
        if unrestricted:continue
        starts=first[token] if not step else [i for i in starts if i+step<len(src) and src[i+step]==token]
        decoded=tok.decode(tokens).strip()
        valid=None
        for i in sorted(starts):
            surface=passage[enc.offset_mapping[i][0]:enc.offset_mapping[i+step][1]].strip()
            if surface and surface==decoded:
                valid=surface
                break
    return dict(text=tok.decode(tokens) if unrestricted else valid or "",tokens=tokens,stop="length" if unrestricted or valid is not None else "abstain")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--passage",required=True);p.add_argument("--question",required=True)
    p.add_argument("--arm",choices=("radial","base","free","fixed","lowrank"),default="radial")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=p.parse_args()
    torch.set_num_threads(2)
    reader=Reader(device=args.device)
    if args.arm not in ("base","free"): reader.restore(modes=(args.arm,))
    print(json.dumps(answer(reader,args.passage,args.question,args.arm),ensure_ascii=False))
