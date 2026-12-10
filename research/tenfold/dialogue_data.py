"""Prepare pinned bilingual recovery streams and reserve assistant answers."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import requests
from transformers import AutoTokenizer

from research.chat_assets import checksum
from research.story.train import write

REV = "312afb4f76391145c6902f765bb51691c09a12f5"
HOME = Path(".local/tenfold-dialogue")
OUT = Path("evidence/tenfold-dialogue")
PRETRAIN = Path.home()/".cache/huggingface/hub/datasets--jingyaogong--minimind_dataset/snapshots"/REV/"pretrain_t2t_mini.jsonl"
PRETRAIN_SHA = "6dd6716c84ab36897bdbfc7f88e04f4441c48c1ab7ecee88ce0b0e7d4685560c"
SFT_BYTES = 1739201170


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def language(s):
    cjk = len(re.findall(r"[\u3400-\u9fff]",s))
    latin = len(re.findall(r"[A-Za-z]",s))
    if cjk>=5 and cjk*3>=latin:
        return "zh"
    if latin>=20 and latin>=8*cjk:
        return "en"
    return None


def chunks(kind):
    size = 2**21
    total = SFT_BYTES if kind=="sft" else PRETRAIN.stat().st_size
    for start in np.linspace(0,total-size,24,dtype=np.int64):
        lo,hi = int(start),int(start)+size-1
        if kind=="sft":
            path = HOME/f"sft-{lo}-{hi}.part"
            if not path.exists():
                url = f"https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/{REV}/sft_t2t_mini.jsonl?range={lo}-{hi}"
                resp = requests.get(url,headers={"Range":f"bytes={lo}-{hi}"},timeout=40)
                if resp.status_code!=206 or resp.headers.get("content-range")!=f"bytes {lo}-{hi}/{total}" or len(resp.content)!=size:
                    raise ValueError("Publisher range mismatch")
                path.write_bytes(resp.content)
            raw = path.read_bytes()
        else:
            with PRETRAIN.open("rb") as f:
                f.seek(lo)
                raw = f.read(size)
        lines = raw.split(b"\n")
        if lo: lines = lines[1:]
        if hi+1<total: lines = lines[:-1]
        yield dict(start=lo,end=hi,sha256=hashlib.sha256(raw).hexdigest()),[json.loads(s) for s in lines if s.strip()]


def dialogue(user,codec):
    return codec.apply_chat_template([dict(role="user",content=user)],tokenize=False,
                                     add_generation_prompt=True,open_thinking=False)


def probes():
    names = {"en":["Anna","Ben","Cora","Dan","Eva","Finn","Grace","Hugo","Iris"],
             "zh":["小明","小红","小林","小雨","小云","小江","小叶","小山","小青"]}
    rows = []
    for lang,n in names.items():
        en = lang=="en"
        colors = ["red","blue","green","black","white","pink","yellow","brown","purple"] if en else list("红蓝绿黑白粉黄棕紫")
        places = ["box","drawer","basket","bag","cup","jar","tin","vase","bowl"] if en else ["箱子","抽屉","篮子","袋子","杯子","罐子","铁盒","花瓶","碗"]
        for i in range(8):
            for task in ("property","recipient","location","arithmetic"):
                pair = []
                for j in range(2):
                    a,b = (i,i+1) if j==0 else (i+1,i)
                    if task=="property":
                        prompt = (f"{n[i]}'s hat is {colors[a]}. {n[i+1]}'s hat is {colors[b]}. What color is {n[i]}'s hat?" if en
                                  else f"{n[i]}的帽子是{colors[a]}色，{n[i+1]}的帽子是{colors[b]}色。{n[i]}的帽子是什么颜色？")
                        answer = colors[a]+("" if en else "色")
                    elif task=="recipient":
                        prompt = f"{n[a]} gave the only key to {n[b]}. Who now has the key?" if en else f"{n[a]}把唯一的钥匙交给{n[b]}。现在谁拿着钥匙？"
                        answer = n[b]
                    elif task=="location":
                        prompt = f"A coin was moved from the {places[a]} to the {places[b]}. Where is it now?" if en else f"一枚硬币从{places[a]}移到了{places[b]}。现在硬币在哪里？"
                        answer = places[b]
                    else:
                        x,y = i+3,2*j+1
                        prompt = f"What is {x} + {y}? Use digits." if en else f"{x} 加 {y} 等于多少？用阿拉伯数字回答。"
                        answer = str(x+y)
                    prompt += " Reply with only the answer." if en else "只写答案。"
                    pair.append(dict(prompt=prompt,answer=answer))
                rows.append(dict(lang=lang,task=task,id=f"{lang}-{task}-{i}",rows=pair))
    return rows


def main():
    HOME.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    assert checksum(PRETRAIN)==PRETRAIN_SHA
    tokenizer = AutoTokenizer.from_pretrained("../minimind/model",local_files_only=True)
    meta = {"sft":[],"pretrain":[]}
    pool = {"en":{},"zh":{}}
    for address,lines in chunks("sft"):
        meta["sft"].append(address)
        for doc in lines:
            turns = doc.get("conversations",[])
            if len(turns)<2 or [t.get("role") for t in turns[:2]]!=["user","assistant"]: continue
            user,answer = [t["content"].strip() for t in turns[:2]]
            lang = language(user+" "+answer)
            if not lang or not user or not answer: continue
            h = digest(user+"\0"+answer)
            pool[lang][h]=(user,answer)
    test = {}
    blocked = set()
    test_ids = set()
    for lang,docs in pool.items():
        test[lang]=[]
        for h in sorted(docs,key=lambda k:digest("assessment:"+k)):
            user,answer = docs[h]
            if user in blocked or answer in blocked or min(len(user),len(answer))<8: continue
            ids = tokenizer.encode(answer,add_special_tokens=False)[:128]
            while ids:
                text=tokenizer.decode(ids,clean_up_tokenization_spaces=False)
                if answer.startswith(text) and tokenizer.encode(text,add_special_tokens=False)==ids: break
                ids.pop()
            if not ids: continue
            test[lang].append(dict(id=h,user=user,answer=text,full_answer_sha256=digest(answer)))
            blocked.update((user,answer,text)); test_ids.add(h)
            if len(test[lang])==64: break
        if len(test[lang])!=64: raise ValueError(f"Insufficient conversation coverage in {lang}")
    excluded = re.compile("|".join(re.escape(s) for s in sorted(blocked,key=len,reverse=True)))
    sources = {}
    def make_stream(kind,lang,docs):
        tokens,mask,keys=[],[],[]
        for h,first,second in docs:
            if h in test_ids or excluded.search(first) or (second and excluded.search(second)): continue
            if second:
                prefix=tokenizer.encode(dialogue(first,tokenizer),add_special_tokens=False)
                target=tokenizer.encode(second,add_special_tokens=False)+[tokenizer.eos_token_id]
                ids=prefix+target
                use=[0]*len(prefix)+[1]*len(target)
            else:
                ids=[tokenizer.bos_token_id,*tokenizer.encode(first,add_special_tokens=False),tokenizer.eos_token_id]
                use=[0]+[1]*(len(ids)-1)
            tokens.extend(ids); mask.extend(use); keys.append(h)
            if len(tokens)>=2400000: break
        if len(tokens)<192*8: raise ValueError("Insufficient training data")
        base=f"{kind}-{lang}"
        arr=np.asarray(tokens,dtype="<u2"); flags=np.asarray(mask,dtype="u1")
        arr.tofile(HOME/(base+".u16")); flags.tofile(HOME/(base+".mask"))
        sources[base]=dict(documents=len(keys),tokens=len(arr),target_tokens=int(flags.sum()),source_ids=keys,
                           tokens_sha256=checksum(HOME/(base+".u16")),mask_sha256=checksum(HOME/(base+".mask")))
    for lang,docs in pool.items():
        make_stream("sft",lang,((h,*docs[h]) for h in sorted(docs,key=lambda k:digest("train:"+k))))
    pre={"zh":{},"en":{}}
    for address,lines in chunks("pretrain"):
        meta["pretrain"].append(address)
        for row in lines:
            t=row["text"].strip(); lang=language(t)
            if lang: pre[lang][digest(t)]=t
    for lang,docs in pre.items():
        make_stream("pretrain",lang,((h,docs[h],None) for h in sorted(docs,key=lambda k:digest("train:"+k))))
    write(HOME/"test.json",test)
    write(OUT/"data.json",dict(revision=REV,full_pretrain_sha256=PRETRAIN_SHA,ranges=meta,sources=sources,
          test_ids={k:[r["id"] for r in v] for k,v in test.items()},test_sha256=checksum(HOME/"test.json"),
          protocol=checksum(Path("research/tenfold/minimind-protocol.md")),probes=probes()))


if __name__=="__main__":
    main()
