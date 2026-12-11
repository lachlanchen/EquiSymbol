"""Repeat the registered table questions at the full public response budget."""
import fcntl,gc,gzip,json,os,re,time
from decimal import Decimal
import torch
from research.public_qa_data import sha,write
from research.public_qa_run import CONTROLS,load
from research.public_qa_score import paired
from research.table_reasoning import OUT,ROOT,PARENT,cohort,pictured,turns
from research.vision_paths import gpu_lock
from radial.long_vision import LongVisionChat

@torch.inference_mode()
def run():
    lock=gpu_lock().with_name("ilm_gpu"+os.environ["EQUISYMBOL_BENCH_GPU"]+".lock").open("a+")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ss=cohort("test-bus");ms=cohort("test-math")
    result={};hits={};hashes={}
    for arm,weight in [("stock",None),("dialogue",PARENT),("table",ROOT/"table.safetensors")]:
        if weight is None:model,proc=load("stock")
        else:
            chat=LongVisionChat("cuda",CONTROLS/"natural-formation.safetensors",weight)
            model,proc=chat.model.eval(),chat.processor
        proc.tokenizer.padding_side="left"
        defs=model.generation_config.eos_token_id
        stops=set(defs) if isinstance(defs,list) else {defs}
        def generate(records):
            out=[]
            for i in range(0,len(records),12):
                batch=records[i:i+12]
                prompts=[proc.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for _,m,_ in batch]
                inp=proc(text=prompts,images=[pictured(p) for _,_,p in batch],return_tensors="pt",padding=True).to("cuda")
                assert inp.input_ids.shape[1]<=4096
                seqs=model.generate(**inp,do_sample=False,max_new_tokens=512)[:,inp.input_ids.shape[1]:].cpu().tolist()
                for (key,_,_),seq in zip(batch,seqs):
                    j=next((n for n,t in enumerate(seq) if t in stops),None)
                    ids=seq[:j+1] if j is not None else seq
                    out.append(dict(id=key,ids=ids,stop="eos" if j is not None else "cap",reply=proc.tokenizer.decode(ids,skip_special_tokens=True).strip()))
            return out
        start=time.monotonic()
        first=generate([(s["id"],turns(s["questions"][0]),s["page"]) for s in ss])
        second=generate([(s["id"],turns(s["questions"][1],s["questions"][0],r["reply"]),s["page"]) for s,r in zip(ss,first)])
        numeric=generate([(m["id"],turns(m["question"]),m["page"]) for m in ms])
        records=[first,second,numeric]
        path=OUT/(arm+"-512.json.gz");path.write_bytes(gzip.compress(json.dumps(records,ensure_ascii=False).encode(),mtime=0))
        hashes[arm]=sha(path)
        h={"strict":[],"last_pair":[],"numeric":[]}
        for s,r1,r2 in zip(ss,first,second):
            strict=[];loose=[]
            for r,a in zip((r1,r2),s["answers"]):
                times=re.findall(r"(?<![0-9])[0-9]{1,2}:[0-9]{2}(?![0-9])",r["reply"].replace("：",":"))
                expected=a.split(" → ");ok=r["stop"]=="eos"
                strict.append(ok and list(dict.fromkeys(times))==expected)
                loose.append(ok and times[-2:]==expected)
            h["strict"].append(all(strict));h["last_pair"].append(all(loose))
        for m,r in zip(ms,numeric):
            ns=re.findall(r"-?\d+(?:\.\d+)?",r["reply"].replace(",",""))
            h["numeric"].append(bool(ns and r["stop"]=="eos" and Decimal(ns[-1])==Decimal(m["answer"].replace(",",""))))
        hits[arm]=h
        result[arm]=dict(correct={k:sum(v) for k,v in h.items()},caps=[sum(r["stop"]=="cap" for r in g) for g in records],
            tokens=sum(len(r["ids"]) for g in records for r in g),seconds=time.monotonic()-start)
        print("full budget",arm,result[arm],flush=True)
        if weight is not None:del chat
        del model,proc;gc.collect();torch.cuda.empty_cache()
    write(OUT/"long-answers.json",dict(primary=sha(OUT/"scores.json"),archives=hashes,scores=result,groups={"strict":32,"last_pair":32,"numeric":120},
        comparisons={k:{a:paired(hits["table"][k],hits[a][k]) for a in ("stock","dialogue")} for k in hits["table"]},per_case=hits,
        batch_size=12,token_cap=512,scope="Post-hoc duration sensitivity, final timestamp pair additionally allows explanatory text."))

if __name__=="__main__":run()
