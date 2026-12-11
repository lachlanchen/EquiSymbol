"""Count final time pairs with explanations and mere mentions in both frozen panels."""
import gzip
import json
from pathlib import Path
import re

from research.public_qa_data import WORK, sha, write


def main():
    studies={}
    for folder,work,fields in (("vision-bridge-v1","vision-bridge",("bus_first","bus_second")),
                                ("vision-bridge-midpoint-v1","vision-midpoint",("first","second"))):
        root=Path("evidence")/folder
        result=json.loads((root/"result.json").read_bytes())
        freeze=json.loads((root/"freeze.json").read_bytes())
        assert sha(root/"freeze.json")==result["freeze"]
        sources=json.loads((WORK/work/"bus.json").read_bytes())
        study={}
        for arm,receipt in freeze["arms"].items():
            archive=root/(arm+".json.gz")
            assert sha(archive)==receipt["sha256"]
            streams=json.loads(gzip.decompress(archive.read_bytes()))
            measures={k:[] for k in ("strict","final_pair","mentions_both","both_stopped")}
            for i,c in enumerate(sources):
                values={k:[] for k in measures}
                for j,f in enumerate(fields):
                    r=streams[f][i]; assert r["id"]==c["id"]
                    ts=re.findall(r"(?<!\d)\d{1,2}:\d\d(?!\d)",r["reply"].replace("：",":"))
                    expected=c["answers"][j].split(" → ")
                    stopped=r["stop"]=="eos"
                    values["strict"].append(stopped and list(dict.fromkeys(ts))==expected)
                    values["final_pair"].append(stopped and ts[-2:]==expected)
                    values["mentions_both"].append(all(t in ts for t in expected))
                    values["both_stopped"].append(stopped)
                for k,v in values.items():
                    measures[k].append(all(v))
            assert measures["strict"]==result["per_case"][arm]["bus"]
            study[arm]={k:sum(v) for k,v in measures.items()}
        studies[folder]=dict(n=len(sources),freeze=sha(root/"freeze.json"),measures=study)
    write(Path("evidence/vision-bridge-midpoint-v1/answer-format.json"),studies)
    print(studies)

if __name__=="__main__":
    main()
