"""Export the fixed update/first-seed checkpoint after external qualification."""
import argparse
from pathlib import Path
import json
import shutil
from tokenizers import Tokenizer

from research.parity import OUT, LOCAL, sha, prepared, partition
from radial.train import WIDTH, LENGTH, LAYERS,dump


def export(domain,endpoint="updates"):
    selector=json.loads((OUT/"selection.json").read_text())["choices"][domain]
    scores=json.loads((OUT/(domain+"-external.json")).read_text())
    if not scores["report"][endpoint]["comparisons"]["flat"]["parity"]:raise ValueError("Compact checkpoint missed fresh-data criterion")
    prefix=f"fit-{domain}-101-{selector}"
    state=LOCAL/(prefix+"-"+endpoint+".safetensors")
    expected=json.loads((OUT/(prefix+".json")).read_text())["endpoints"][endpoint]["weights"]
    if sha(state)!=expected:raise ValueError("Checkpoint digest mismatch")
    folder=Path("models")/(domain+"-lexical"+("-time" if endpoint=="time" else ""))
    folder.mkdir(parents=True,exist_ok=True)
    shortlist,rank=map(int,selector[3:].split("x"))
    if domain=="python":
        base=Path("model")
        cfg=json.loads((base/"config.json").read_text())
        prior=cfg["prior"]
        for file in ("tokenizer.json","memory1.npz","memory2.npz","CPython-LICENSE.txt"):
            shutil.copyfile(base/file,folder/file)
    else:
        _,_,encoder,prior,tables,_=prepared(domain)
        prior=prior.tolist()
        encoder.save(str(folder/"tokenizer.json"))
        for order,table in enumerate(tables,1):table.save(folder/f"memory{order}.npz")
    cfg=dict(size=len(prior),groups=partition(prior,shortlist),prior=prior,width=WIDTH,context=LENGTH,
             layers=LAYERS,boundary=len(prior)-1,format=2,rank=rank)
    dump(folder/"config.json",cfg)
    shutil.copyfile(state,folder/"weights.safetensors")
    files=("config.json","tokenizer.json","weights.safetensors","memory1.npz","memory2.npz")
    dump(folder/"sha256.json",{filename:sha(folder/filename) for filename in files})
    print(folder,expected)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("domain")
    parser.add_argument("--endpoint", choices=("time","updates"),default="updates")
    args=parser.parse_args()
    export(args.domain,args.endpoint)
