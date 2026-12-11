import fcntl
import gc
import json
import time
from pathlib import Path

import torch

from radial.vision_chat import PROMOTED, VisionChat
from radial.vision_lossless_native import load_native
from radial.vision_weight_storage import resident_bytes
from research.chat_assets import checksum
from research.train_vision_chat import PUBLIC, records
from research.vision_data import WORK, atom
from research.vision_exact_replay import sample, training
from research.vision_paths import gpu_lock


def main():
    parent = PUBLIC / "exact-storage/result.json"
    prior = json.loads(parent.read_text())
    root = PUBLIC / "native-storage"
    root.mkdir(exist_ok=True)
    if (root/"result.json").exists():
        return
    if checksum(PROMOTED) != prior["weights"] or not prior["free_and_score_parity"] or prior["training_parity"]:
        raise ValueError("Expected the recorded initial gradient discrepancy")
    torch.set_num_threads(2)
    train, held = [records(WORK / (name+".jsonl")) for name in ("train","test")]
    runs = {}
    for arm in ("bf16","native"):
        torch.manual_seed(20261211)
        start = time.perf_counter()
        chat = VisionChat("cuda",PROMOTED) if arm=="bf16" else load_native("cuda",PROMOTED,verify=True)
        torch.cuda.synchronize()
        restore = time.perf_counter()-start
        result = dict(restore_s=restore, resident_bytes=resident_bytes(chat), packing=getattr(chat,"packing",None),
                      answers=sample(chat,held),training=training(chat,train))
        runs[arm] = result
        atom(root/(arm+".json"),result)
        print(arm,result["resident_bytes"],result["training"]["peak"],flush=True)
        del chat
        gc.collect()
        torch.cuda.empty_cache()
    a, b = runs["bf16"], runs["native"]
    u, v = a["training"]["steps"], b["training"]["steps"]
    equal = [all(x[k]==y[k] for k in x if k!="seconds") for x,y in zip(u,v)]
    old=json.loads((parent.parent/"bf16.json").read_text())
    baseline_repeats=all(all(x[k]==y[k] for k in x if k!="seconds") for x,y in zip(u,old["training"]["steps"]))
    parity = a["answers"]==b["answers"]
    lower = b["training"]["peak"] < a["training"]["peak"]
    result = dict(weights=prior["weights"], prior=checksum(parent), model=checksum(Path("radial/vision_lossless_native.py")),
                  codec=checksum(Path("radial/vision_lossless.py")), cuda=checksum(Path("radial/vision_lossless_cuda.py")),
                  checker=checksum(Path(__file__)), protocol=checksum(Path("research/vision-native-storage.md")),
                  packing=b["packing"], steps_equal=equal, baseline_repeats=baseline_repeats, free_and_score_parity=parity,
                  lower_peak=lower, qualified=bool(all(equal) and baseline_repeats and parity and lower),
                  training_peak_ratio=b["training"]["peak"]/a["training"]["peak"],
                  seconds_ratio=sum(x["seconds"] for x in v)/sum(x["seconds"] for x in u),
                  files={name+".json":checksum(root/(name+".json")) for name in runs})
    atom(root/"result.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    with gpu_lock().open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        main()
