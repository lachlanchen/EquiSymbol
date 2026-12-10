"""Check all browser next-token probabilities against the released CPU model."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from radial.story import StoryLM
from radial.story_common import CommonExitLM
from research.chat_assets import checksum
from research.story.data import BOUNDARY, Codec
from research.story.train import write

PROMPTS = ["", "The little fox found a key under the snow.", "Mia opened her umbrella. Inside it was",
           "The clock read 12:05.\nWhy?", "星と月🌙", "One day " * 22]


@torch.inference_mode()
def run(folder, output):
    torch.set_num_threads(1)
    manifest=json.loads((folder/"release.json").read_text())
    for f,pin in manifest["files"].items():
        assert checksum(folder/f)==pin
    cfg=json.loads((folder/"codec.json").read_text())
    codec=Codec(cfg["words"])
    model=CommonExitLM(cfg["layout"]) if manifest["arm"]=="common-exit" else StoryLM(cfg["layout"])
    model.load_state_dict(load_file(str(folder/"story.safetensors")))
    model.eval()
    script="research/story/browser_check.mjs"
    browser=json.loads(subprocess.check_output(["node",script,str(folder),json.dumps(PROMPTS)]))
    records=[]
    for prompt,row in zip(PROMPTS,browser):
        tokens=codec.encode(prompt)
        assert tokens==row["tokens"] and prompt==row["decoded"]
        a=model.next_logp(torch.tensor([[BOUNDARY,*tokens]])).exp()[0].numpy()
        b=np.asarray(row["next"])
        err=float(np.max(np.abs(a-b)))
        assert err<3e-5 and a.argmax()==b.argmax() and abs(b.sum()-1)<1e-5
        records.append({"prompt":prompt,"token_count":len(tokens),"max_absolute_error":err,
                        "total_variation":float(np.abs(a-b).sum()/2),"top_id":int(a.argmax()),
                        "sample_id_js_seed23":row["sampled"]})
    write(output,{"model":manifest,"engine_sha256":checksum(Path("docs/engine.mjs")),"rows":records})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    run(args.folder,args.output)
