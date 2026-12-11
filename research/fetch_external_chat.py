"""Restore the public evaluation inputs and candidate using signed dataset bytes."""
import argparse
import json
import os
from pathlib import Path
import requests
from safetensors.numpy import load_file
from research.public_qa_data import FILES,OUT,RAW,WORK,data,materialize_inputs,sha
from research.dialogue_stage_data import EVAL,FILENAME,LOCAL,OUT as DIALOGUE

MGSM="https://raw.githubusercontent.com/google-research/url-nlp/452a21ad3dae5668c06ceeac21ff073e1e40f9be/mgsm/"
XQUAD="https://raw.githubusercontent.com/google-deepmind/xquad/7d30520c717524000f0d9d2f9c10a069acd9d285/"
ARC="https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/test-00000-of-00001.parquet"

def retrieve(path,url,digest):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file() and sha(path)==digest:
        return
    tmp=path.with_suffix(".download")
    with requests.get(url,stream=True,timeout=(10,120)) as res:
        res.raise_for_status()
        with tmp.open("wb") as f:
            for block in res.iter_content(1<<20):
                f.write(block)
    if sha(tmp)!=digest:
        raise ValueError(f"Retrieved bytes do not match the registered release: {path.name}")
    tmp.replace(path)

def main(with_fit,with_tables=False):
    for name,digest in FILES.items():
        url=MGSM+name if name.startswith("mgsm") else XQUAD+name if name.startswith("xquad") else ARC
        retrieve(RAW/name,url,digest)
    materialize_inputs(data(),json.loads((OUT/"overlap.json").read_bytes()))
    reservation=json.loads((OUT/"reservation.json").read_bytes())
    for name in ("inputs","references"):
        if sha(WORK/(name+".json"))!=reservation[name]:
            raise ValueError(f"Restored {name} differ. Check the registered font on this workstation.")
    pin=json.loads((OUT/"checkpoints.json").read_bytes())
    path=Path("models/vision-chat/controls/long-vision-5760.safetensors")
    if sha(path)!=pin["weights"]["trained5760"]:
        raise ValueError("Unexpected published adapter")
    dst=WORK/"trained.safetensors"
    if not dst.exists():
        dst.symlink_to(os.path.relpath(path,dst.parent))
    x=load_file(path)
    for k in pin["scaled"]:
        x[k]*=.5
    from safetensors.torch import save_file as torch_save
    import torch
    target=WORK/"half.safetensors"
    if not target.exists() or sha(target)!=pin["weights"]["half5760"]:
        torch_save({k:torch.from_numpy(v) for k,v in x.items()},str(target))
    if sha(dst)!=pin["weights"]["trained5760"] or sha(target)!=pin["weights"]["half5760"]:
        raise ValueError("Restored adapter hash mismatch")
    d=json.loads((DIALOGUE/"sources.json").read_bytes())
    prefix=f'https://raw.githubusercontent.com/google-research/google-research/{d["ifeval_revision"]}/instruction_following_eval/'
    for name,digest in {**d["reference_code"],FILENAME:d["original_ifeval"]}.items():
        retrieve(EVAL/name,prefix+name,digest)
    if with_fit:
        base=f'https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/{d["dataset_revision"]}/data/'
        for name,suffix in [("train","b42a775f407cee45"),("validation","134b8fd0c89408b6")]:
            retrieve(LOCAL/name,base+f"{name}-00000-of-00001-{suffix}.parquet",d[name])
    if with_tables:
        from research.table_reasoning_data import PINS,ROOT
        base="https://raw.githubusercontent.com/lupantech/PromptPG/5a1a52214521590b075f545b76a4f5ce666345e3/data/tabmwp/"
        urls={"archived.zip":"https://cdn.mbtace.com/archive/20261103.zip",
              "train.json":base+"problems_train.json","test1k.json":base+"problems_test1k.json"}
        for name,url in urls.items():
            retrieve(ROOT/name,url,PINS[name])
    print("Verified the 380 original requests, reference answers, two training snapshots and the official instruction checkers.")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--conversation-data",action="store_true");p.add_argument("--tables",action="store_true")
    args=p.parse_args();main(args.conversation_data,args.tables)
