"""Publish and recount the two systems' actual article replies from the sealed native ledgers."""
import gzip
import json
from pathlib import Path
from statistics import mean

from transformers import AutoTokenizer
from research.chat_assets import checksum
from research.vision_data import atom, digest
from research.vision_grounded_data import load
from research.vision_paired_data import PRIVATE, PUBLIC
from research.vision_retention_data import comparison
from research.score_paired_reading import literal, material


def main():
    cases, systems = material()
    result=load(PUBLIC/"decision.json")
    base=Path(".local/multimodal/base")
    tokenizer=AutoTokenizer.from_pretrained(base, local_files_only=True)
    stops=load(base/"generation_config.json")["eos_token_id"]
    stops={stops} if isinstance(stops,int) else set(stops)
    stream=[]
    changes={}
    counts={}
    for system,outputs in systems.items():
        correct=both=tokens=decisions=span=0
        for index,(r,o) in enumerate(zip(cases,outputs,strict=True)):
            hits=[]
            for j,(q,answers) in enumerate(zip(r["questions"],o["questions"],strict=True)):
                row=dict(system=system,group=r["group"],corpus=r["corpus"],question_id=q["id"])
                for mode,key in (("matched","image"),("exchanged","donor")):
                    answer=answers[mode]
                    if answer is None:
                        assert j==1 and mode=="exchanged"
                        continue
                    ids=answer["ids"]
                    assert tokenizer.decode(ids,skip_special_tokens=True)==answer["text"]
                    assert (ids[-1] in stops)==(answer["stop"]=="eos")
                    row[mode]=dict(image=r[key],token_ids=ids,stop=answer["stop"],text=answer["text"],
                                   route=answer["evidence"]["selected"],adapter=answer["evidence"]["adapter"])
                    tokens+=len(ids)
                    decisions+=1
                stream.append(json.dumps(row,ensure_ascii=False,separators=(",",":")))
                text=answers["matched"]["text"]
                _,ex=comparison(text,q["answers"],"zh")
                present=any(literal(a) in literal(text) for a in q["answers"])
                sibling=any(literal(a) in literal(text) for a in r["questions"][1-j]["answers"])
                span+=int(present and not sibling)
                correct+=ex
                hits.append(ex)
                observed=result["rows"][system][index]["questions"][j]
                assert observed["reply"]==digest(text.encode()) and observed["exact"]==ex
                changes.setdefault(q["id"],[]).append(dict(exact=ex,span=int(present and not sibling),
                    whole=observed.get("whole"),prompt=q["prompt"],answers=q["answers"],actual=text,corpus=r["corpus"]))
            both+=int(all(hits))
        expected=result["counts"][system]["all"]
        assert (correct,both,span,decisions)==(expected["exact"],expected["both"],expected["span"],192)
        counts[system]=dict(exact=correct,both=both,span=span,requests=decisions,tokens=tokens)
    file=PUBLIC/"article-outputs.jsonl.gz"
    file.write_bytes(gzip.compress(("\n".join(stream)+"\n").encode(),mtime=0))
    specimens={}
    for metric in ("exact","whole","span"):
        for label,sign in (("gain",1),("loss",-1)):
            cases_met=[dict(id=key,corpus=a["corpus"],question=a["prompt"],answers=a["answers"],
                        previous=a["actual"],updated=b["actual"]) for key,(a,b) in changes.items()
                        if a[metric] is not None and sign*(b[metric]-a[metric])>0]
            specimens[metric+"_"+label]=dict(n=len(cases_met),first=cases_met[0] if cases_met else None)
    atom(PUBLIC/"recount.json",dict(ledger=checksum(file),decision=checksum(PUBLIC/"decision.json"),counts=counts,
        specimens=specimens,tokenizer=checksum(base/"tokenizer.json")))
    print(counts)


if __name__=="__main__":
    main()
