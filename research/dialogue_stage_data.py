"""Select distinct human conversation trees and reserve external instruction checks."""
import json
import re
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from research.public_qa_data import OUT as FIRST, WORK, data, norm, rank, screen, sha, write

OUT=Path("evidence/dialogue-stage-v1")
LOCAL=WORK/"dialogue"
EVAL=WORK/"ifeval/instruction_following_eval"
FILENAME="data/input_data.jsonl"
STEPS=256
FLAGGED={"spam","pii","not_appropriate","sexual_content","hate_speech","violence","lang_mismatch"}
LINK=re.compile(r"https?://|<\|im_(?:start|end)\|>")

def select_records(path,tok):
    cols=["message_id","parent_id","text","role","lang","review_result","rank","deleted","synthetic","labels","message_tree_id"]
    byid={r["message_id"]:r for r in pq.read_table(path,columns=cols).to_pylist()}
    out=[]
    for leaf in byid.values():
        if leaf["role"]!="assistant" or leaf["lang"] not in ("en","zh") or leaf["rank"]!=0:
            continue
        cur=leaf
        chain=[]
        while cur is not None:
            labels=cur["labels"] or {}
            score=dict(zip(labels.get("name",[]),labels.get("value",[])))
            if (cur["lang"]!=leaf["lang"] or cur["synthetic"] or cur["deleted"] or not cur["review_result"] or
                any(score.get(k,0)>=.5 for k in FLAGGED) or LINK.search(cur["text"]) or len(cur["text"])>3200):
                break
            chain.append(cur)
            if not cur["parent_id"]:
                cur=None
            else:
                cur=byid[cur["parent_id"]]
        if cur is not None or len(chain) not in (2,4,6):
            continue
        chain.reverse()
        turns=[dict(role=("user" if x["role"]=="prompter" else "assistant"),content=x["text"].strip()) for x in chain]
        if [r["role"] for r in turns] != ["user","assistant"]*(len(turns)//2):
            raise ValueError("Invalid conversation history")
        target=len(tok.encode(turns[-1]["content"],add_special_tokens=False))+1
        if not 5<=target<=256:
            continue
        length=sum(len(tok.encode(t["content"],add_special_tokens=False))+10 for t in turns)
        if length>960:
            continue
        out.append(dict(id=leaf["message_id"],group=leaf["message_tree_id"],lang=leaf["lang"],turns=turns,
                        multi=len(chain)>2))
    return out

def select(rows,n,used,signatures):
    result=[]
    for r in sorted(rows,key=lambda r:rank("human/"+r["id"])):
        keys={norm(t["content"]) for t in r["turns"] if len(norm(t["content"]))>=25}
        if r["group"] in used or keys & signatures:
            continue
        used.add(r["group"]);signatures.update(keys);result.append(r)
        if len(result)==n:break
    return result

def main():
    tok=AutoTokenizer.from_pretrained(".local/multimodal/base",local_files_only=True)
    records=select_records(LOCAL/"train",tok)
    valid=select_records(LOCAL/"validation",tok)
    if set(r["group"] for r in records)&set(r["group"] for r in valid):
        raise ValueError("Conversation tree assigned to both splits")
    ins=list(map(json.loads,(EVAL/FILENAME).read_text().splitlines()))
    probe=[dict(id="ifeval/"+str(r["key"]),question=r["prompt"]) for r in ins]
    used,seens=set(),set()
    # Multi-turn validation sampled independently of trained weights and replies.
    val=select([r for r in valid if r["multi"] and r["lang"]=="zh"],12,used,seens)
    val+=select([r for r in valid if r["multi"] and r["lang"]=="en"],48-len(val),used,seens)
    for v in val:
        probe.append(dict(id=v["id"],question=v["turns"][-2]["content"],aliases=[v["turns"][0]["content"]]))
    audit=screen(probe)
    val=[r for r in val if r["id"] not in audit["matches"]]
    enrolled=sorted((r for r in probe if r["id"].startswith("ifeval/") and r["id"] not in audit["matches"]),
                    key=lambda r:rank(r["id"]))[:64]
    # Compare each eligible new conversation to all three public benchmark pools and IFEval.
    import ahocorasick
    needles={norm(s) for r in [*data(),*probe] for s in [r["question"],r.get("passage",""),*r.get("aliases",[])] if len(norm(s))>=8}
    ac=ahocorasick.Automaton()
    for s in needles: ac.add_word(s,s)
    ac.make_automaton()
    before=len(records)
    records=[r for r in records if not any(next(ac.iter(norm(t["content"])),None) is not None for t in r["turns"])]
    train=[]
    for multi in (True,False):
        pool=[r for r in records if r["multi"]==multi]
        part=select([r for r in pool if r["lang"]=="zh"],128,used,seens)
        part+=select([r for r in pool if r["lang"]=="en"],384-len(part),used,seens)
        if len(part)!=384:
            raise ValueError(("Insufficient conversation families",multi,len(part)))
        train.extend(part)
    train.sort(key=lambda r:rank("fit-order/"+r["id"]))
    write(LOCAL/"turns.json",train)
    write(LOCAL/"validation.json",val)
    write(LOCAL/"ifeval.json",[dict(id=r["id"],task="ifeval",prompt=r["question"]) for r in enrolled])
    write(OUT/"sources.json",dict(dataset_revision="fdf72ae0827c1cda404aff25b6603abec9e3399b",
          ifeval_revision="e6890f85757dd84e27ca6df2dd30651dafad28e0",train=sha(LOCAL/"train"),validation=sha(LOCAL/"validation"),
          original_ifeval=sha(EVAL/FILENAME),reference_code={p.name:sha(p) for p in sorted(EVAL.glob("*.py"))},
          training_rows=sha(LOCAL/"turns.json"),validation_rows=sha(LOCAL/"validation.json"),inputs=sha(LOCAL/"ifeval.json"),
          steps=STEPS,train_groups=[r["group"] for r in train],train_counts=Counter(f'{r["lang"]}/{"multi" if r["multi"] else "single"}' for r in train),
          validation_ids=[r["id"] for r in val],validation_counts=Counter(r["lang"] for r in val),ifeval_ids=[r["id"] for r in enrolled],
          new_conversation_overlap_excluded=before-len(records),local_overlap=audit["matches"],screened_sources=audit["files"]))
if __name__=="__main__":
    main()
