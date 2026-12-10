"""Frozen choice-order and free-reply comparison for the compact reference model."""
import hashlib
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from research.chat_assets import CHECKPOINT, checksum
from research.tenfold.evaluate import MiniMind
from research.train_compact_general import Corpus, evaluate
from research.general_chat_data import write
from radial.compact_general import CompactGeneral, PARENT
from radial.factored_minimind import FactoredMiniMind

ROOT = Path(".local/compact-general/reading")
OUT = Path("evidence/compact-general")
LANGS = ["eng_Latn", "zho_Hans"]
HASHES = ["15af884c2b5994fdc71199e79d553a1864b08ce1b31894aa87f6be925a064a31", "f3b7915eaa27e44225979ffd38708c5beee63d28bea27a91253e5fe68e2fa147"]
FREE = ["Translate into Chinese: The blue cup is under the chair.", "把这句话翻成英文：昨天我们在雨停后一起走回家。",
        "I have five red beads and buy seven more. How many do I have?", "一公里有多少米？请用一句话回答。",
        "Why does a wet towel dry faster in moving air?", "请用两个句子解释汉字“雨”的早期字形和字义。",
        "Write one polite sentence asking your neighbor to return a borrowed ladder.", "小林把杯子递给小王。现在谁拿着杯子？"]


def tokenized(tok, text):
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True,
                                   add_generation_prompt=True, enable_thinking=False, open_thinking=False)


def prompt(row, reverse, lang):
    choices = [row["mc_answer" + str(i)] for i in range(1,5)]
    if reverse:
        choices.reverse()
    return "\n".join([row["flores_passage"], row["question"], *[f"{chr(65+i)}. {s}" for i,s in enumerate(choices)],
                       "Answer with a single letter." if lang == LANGS[0] else "只回答选项的字母。"])


def panel(toks):
    members = []
    for lang, expected in zip(LANGS, HASHES):
        p = ROOT / (lang + ".jsonl")
        if checksum(p) != expected:
            raise ValueError("Belebele source changed")
        members.append({(r["link"],r["question_number"]): r for r in map(json.loads,p.read_text().splitlines())})
    chosen = {}
    for k, row in members[0].items():
        url = k[0]
        if url in chosen or k not in members[1]:
            continue
        rows = [row, members[1][k]]
        if rows[0]["correct_answer_num"] != rows[1]["correct_answer_num"]:
            continue
        if all(len(tokenized(t,prompt(r,rev,lang))) <= 512 for r,lang in zip(rows,LANGS)
               for rev in [False,True] for t in toks):
            chosen[url] = rows
    rank = lambda u: hashlib.sha256(("compact-general-reading|" + u).encode()).hexdigest()
    return [chosen[u] for u in sorted(chosen,key=rank)[:64]]


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    toks = [AutoTokenizer.from_pretrained(p, local_files_only=True) for p in (PARENT, CHECKPOINT)]
    rows = panel(toks)
    if len(rows) != 64:
        raise ValueError("Too few matched URLs")
    results = {}
    for name in ["parent","student","teacher","qwen"]:
        if name == "student":
            net,tok = CompactGeneral.load()
        elif name == "parent":
            net,tok = FactoredMiniMind.load(PARENT)
        elif name == "teacher":
            net = MiniMind()
            tok = net.codec
        else:
            tok=toks[1]
            net=AutoModelForCausalLM.from_pretrained(CHECKPOINT, local_files_only=True, dtype=torch.bfloat16)
        net.cuda().eval()
        def next_scores(seq):
            ids = torch.tensor([seq[-512:]],device="cuda")
            if name == "student":
                g,s=net.parts(net.latent(ids)[:,-1])
                return (g.log_softmax(-1)[:,:,None]+s.log_softmax(-1)).flatten()
            if name == "parent":
                return net(ids)[0,-1]
            if name == "teacher":
                return net.next_logp(ids)[0]
            return net(ids,use_cache=False,logits_to_keep=1).logits[0,-1]
        encoded=[tok.encode(c,add_special_tokens=False) for c in "ABCD"]
        assert all(len(x)==1 for x in encoded)
        letters=[x[0] for x in encoded]
        answers=[]; free=[]
        for pair in rows:
            for r, lang in zip(pair, LANGS):
                gold=int(r["correct_answer_num"])-1
                picks=[int(next_scores(tokenized(tok,prompt(r,rev,lang)))[letters].argmax()) for rev in [False,True]]
                answers.append(dict(url=r["link"],number=r["question_number"],lang=lang,picks=picks,gold=gold,
                                    original=picks[0]==gold,reversed=picks[1]==3-gold,both=picks==[gold,3-gold]))
        for text in FREE:
            seq=tokenized(tok,text)
            ids=[]
            for _ in range(80):
                idx=int(next_scores(seq+ids).argmax())
                if idx==tok.eos_token_id:break
                ids.append(idx)
            free.append(dict(prompt=text,text=tok.decode(ids,skip_special_tokens=True),ids=ids,stop="eos" if idx==tok.eos_token_id else "limit"))
        results[name]={lang:{key:sum(a[key] for a in answers if a["lang"]==lang) for key in ("original","reversed","both")} for lang in LANGS}
        if name=="teacher":
            class TeacherLoss:
                def losses(self,x,y,visual):
                    return net.losses(x,y)[y>=0]
            write(OUT/"full-teacher-test.json",evaluate(TeacherLoss(),Corpus("test")))
        write(OUT/(name+"-reading.json"),dict(answers=answers,free=free))
        print(name,results[name],flush=True)
        del net
        torch.cuda.empty_cache()
    write(OUT/"reading.json",results)

if __name__=="__main__":
    run()
