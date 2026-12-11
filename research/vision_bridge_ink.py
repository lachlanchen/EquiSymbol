"""Compare both native motors at the same decoder states; replay one public request."""
import copy
import fcntl
import gc
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
from safetensors import safe_open
import torch

from radial.vision_bridge import VisionBridgeChat
from research.public_qa_data import sha, write
from research.table_reasoning import pictured, turns
from research.table_reasoning_data import ROOT as TABLE
from research.vision_bridge_data import read, cohort, OUT
from research.vision_bridge_trial import CHECKPOINT, PREVIOUS_WEIGHT
from research.vision_paths import gpu_lock


@torch.inference_mode()
def run():
    frozen, fit = read(OUT/"freeze.json"), read(OUT/"fit.json")
    archive=OUT/"bridge.json.gz"
    assert sha(archive)==frozen["arms"]["bridge"]["sha256"] and sha(CHECKPOINT)==fit["checkpoint"]
    assert sha(PREVIOUS_WEIGHT)==fit["motor_parent"]
    preds=json.loads(gzip.decompress(archive.read_bytes()))["reading"]
    chat=VisionBridgeChat("cuda",checkpoint=CHECKPOINT)
    trained=chat.model.lm_head.motor
    initial=copy.deepcopy(trained)
    with safe_open(str(PREVIOUS_WEIGHT),framework="pt") as raw:
        initial.load_state_dict({k:raw.get_tensor("lm_head.motor."+k) for k in initial.state_dict()})
    rows=[]
    stored=cohort("reading")[:16]
    for src,pred in zip(stored,preds[:16],strict=True):
        assert src["id"]==pred["id"] and pred["page"]==src["page"]
        inp=chat.encode(turns(src["question"]),[pictured(src["page"])])
        n=inp.input_ids.size(1)
        ids=torch.tensor([pred["ids"]],device="cuda")
        inp["input_ids"]=torch.cat([inp.input_ids,ids[:,:-1]],dim=1)
        inp["attention_mask"]=torch.ones_like(inp.input_ids)
        states=chat.model.model(**inp,use_cache=False).last_hidden_state[0,n-1:].float()
        assert states.shape[0]==ids.size(1)
        truth=chat.tiles[ids[0]].flatten(1)>=128
        mask=truth.any(dim=-1)
        entry=dict(id=src["id"],tokens=ids.size(1),visible=int(mask.sum()))
        for name,painter in (("initial",initial),("trained",trained)):
            guess=painter(states)>=0
            overlap=((truth & guess).sum(1)[mask]/(truth | guess).sum(1)[mask]).cpu().tolist()
            entry[name]=overlap
        rows.append(entry)
    diffs=[np.mean(r["trained"])-np.mean(r["initial"]) for r in rows if r["visible"]]
    values=np.asarray(diffs)
    boot=values[np.random.default_rng(20261213).integers(len(values),size=(10000,len(values)))].mean(axis=1)
    patch=OUT/"demo"
    patch.mkdir(exist_ok=True)
    first=stored[0]
    srcfile=patch/"input.png"
    srcfile.write_bytes((TABLE/"pages"/(first["page"]+".png")).read_bytes())
    assert sha(srcfile)==first["page"]
    del chat,initial,trained,states
    gc.collect()
    torch.cuda.empty_cache()
    # The production CLI owns its own restore and generate call.
    reply=subprocess.check_output([sys.executable,"-m","research.chat_long_vision",first["question"],"--architecture","bridge",
        "--checkpoint",str(CHECKPOINT),"--device","cuda","--image",str(srcfile),"--limit","64","--ink",str(patch/"output.png")],text=True)
    record=json.loads(reply)
    assert record["checkpoint"]==fit["checkpoint"]
    count=len(record["ids"])
    with Image.open(patch/"output.png") as ink:
        assert ink.size==(32*min(24,count),16*((count+23)//24))
    write(patch/"reply.json",dict(**record,source=first["page"],question=first["question"],
            reference=first["answer"],same_batch_ids=preds[0]["ids"]==record["ids"],ink_sha256=sha(patch/"output.png")))
    write(OUT/"ink.json",dict(protocol=sha(OUT/"ink-protocol.md"),freeze=sha(OUT/"freeze.json"),rows=rows,
        visible=sum(r["visible"] for r in rows),eligible_passages=len(diffs),
        mean={k:float(np.mean([np.mean(r[k]) for r in rows if r["visible"]])) for k in ("initial","trained")},
        difference=float(values.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),reply=sha(patch/"reply.json")))

if __name__=="__main__":
    with gpu_lock().with_name("ilm_gpu"+os.environ["EQUISYMBOL_BENCH_GPU"]+".lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
