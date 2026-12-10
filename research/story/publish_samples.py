"""Project three matched samples and test scores from a completed experiment."""
import argparse
import json
from pathlib import Path

from research.chat_assets import checksum
from research.story.train import write


def publish(root, output):
    result=json.loads((root/"result.json").read_text())
    test=json.loads((root/"test.json").read_text())
    fit=json.loads((root/"fit.json").read_text())
    arms=("radial","flat","qwen")
    matched=[]
    for i,row in enumerate(test["samples"]["radial"]):
        assert all(test["samples"][a][i]["prompt"]==row["prompt"] for a in arms)
        matched.append({"prompt":row["prompt"], "answers":{a:test["samples"][a][i]["text"] for a in arms}})
    write(output,{"source":root.as_posix(),"test_sha256":checksum(root/"test.json"),"samples":matched,
         "parameters":fit["releases"]["radial"]["parameters"],"tokens":fit["trained_tokens_per_arm"],
         "n_stories":test["n_stories"],"n_wiki":test["n_wiki"],
         "scores":{k:result[k]["bits_per_byte"] for k in ("stories","wiki")}})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("experiment",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    publish(a.experiment,a.output)
