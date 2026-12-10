"""Capture defined snapshots of one running trajectory and reproduce its parameter mean."""
import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file,save_file

from research.chat_assets import checksum
from research.vision_data import WORK,atom

PUBLIC=Path("evidence/multimodal")
DATA=PUBLIC/"data.json"
ROOT=WORK/"trajectory-average"


def capture():
    torch.set_num_threads(1)
    info=json.loads(DATA.read_text())["train"]
    key=info["sha256"]
    end=(info["n"]+3)//4
    desired=[2400,2800,3200,3600,end]
    root=WORK/"rounds"/key
    ROOT.mkdir(parents=True,exist_ok=True)
    paths=[ROOT/f"step-{step}.safetensors" for step in desired]
    if (PUBLIC/"average/snapshots.json").exists():
        return
    for step,path in zip(desired,paths):
        if path.exists():
            continue
        while True:
            progress=root/"progress.json"
            if progress.exists() and json.loads(progress.read_text())["steps"]>=step:
                state=torch.load(root/"state.pt",weights_only=True,map_location="cpu")
                if state["steps"]>step:
                    raise RuntimeError(f"Requested snapshot {step} was missed")
                if state["steps"]==step:
                    tmp=path.with_suffix(".tmp")
                    save_file(state["weights"],str(tmp))
                    os.replace(tmp,path)
                    del state
                    break
                del state
            time.sleep(3)
    values=[load_file(str(p)) for p in paths]
    if any(v.keys()!=values[0].keys() for v in values):
        raise ValueError("Checkpoint keys changed")
    avg={k:torch.stack([v[k].to(torch.float64) for v in values]).mean(0).to(t.dtype) for k,t in values[0].items()}
    path=ROOT/"average.safetensors"
    save_file(avg,str(path))
    atom(PUBLIC/"average/snapshots.json",dict(train=key,protocol=checksum(Path("research/vision-average.md")),
         steps=desired,hashes=[checksum(p) for p in paths],parameters=sum(p.numel() for p in avg.values()),average=checksum(path)))


if __name__=="__main__":
    capture()
