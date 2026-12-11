"""Paired recount of the pre-supplement and first post-supplement free readings."""
import json
import re
from pathlib import Path

import numpy as np
from opencc import OpenCC

from research.long_vision_data import RUN, checksum, json_out


def main():
    dest=Path("evidence/multimodal/long-vision")
    folder=RUN/"edition-clauses"
    panel=json.loads((folder/"development.json").read_bytes())
    normalize=OpenCC("t2s").convert
    def norm(s):
        return normalize(re.sub(r"[\s。；「」『』《》*，、：\u200b]","",s))
    by_step={}
    arrays={}
    seals={}
    for step in (2000,3000):
        path=folder/f"dev-{step:08d}.json"
        rows=json.loads(path.read_bytes())["rows"]
        assert len(rows)==len(panel)==64
        counts={}
        families={}
        for target,row in zip(panel,rows):
            assert (row["group"],row["absent"])==(target["group"],target["absent"])
            s=norm(row["text"])
            clause=norm(target["clause"]) in s
            head=normalize(target["head"]) in s
            refusal=any(x in s for x in ["没有","未见","未提供","无法","未给","缺少","看不到","未收录"])
            both=head and ((refusal and not clause) if target["absent"] else (clause and not refusal))
            assert (head,clause,refusal,both)==(row["head"],row["clause"],row["abstains"],row["correct"])
            fam=families.setdefault(row["group"],{})
            key="missing" if target["absent"] else "intact"
            assert key not in fam
            fam[key]=both
            for k,v in (("head",head),("clause",clause),("abstains",refusal),("whole",both)):
                counts[key+"_"+k]=counts.get(key+"_"+k,0)+int(v)
        assert len(families)==32 and all(set(x)=={"missing","intact"} for x in families.values())
        by_step[step]=counts
        pairs={h:all(x.values()) for h,x in families.items()}
        counts["paired_whole"]=sum(pairs.values())
        arrays[step]=np.array([[int(r["intact"]),int(r["missing"]),int(pairs[h])] for h,r in families.items()])
        seals[step]=checksum(path)
    delta=arrays[3000]-arrays[2000]
    intervals={}
    for i,tag in enumerate(("intact","missing","pair")):
        rng=np.random.default_rng(20261211)
        v=delta[:,i]
        intervals[tag]=dict(gains=int((v>0).sum()),losses=int((v<0).sum()),difference=float(v.mean()),
                            percentile_interval=np.quantile(rng.choice(v,(10000,32)).mean(1),[.025,.975]).tolist())
    development={}
    for step in (0,64,2000):
        d=json.loads((RUN/f"dev-{step:08d}.json").read_bytes())
        development[step]=dict(cross_entropy=d["cross_entropy_nats"],equal_general=d["equal_task_mean"],
            free_exact={task:sum(r["exact"] for r in d["answers"] if r["task"]==task) for task in d["cross_entropy_nats"]})
    json_out(dest/"first-stage-comparison.json",dict(edition=checksum(folder/"seal.json"),raw=seals,
             by_step=by_step,paired=intervals,general_development=development,selection="First development check after 1000 further optimizer steps"))


if __name__=="__main__":
    main()
