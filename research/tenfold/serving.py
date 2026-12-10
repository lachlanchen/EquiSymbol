"""Single-thread CPU restore and greedy throughput of the shipped models."""
import argparse
import hashlib
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

PROMPT = "The little fox opened the wooden box and saw"
MICRO = Path("docs/micro/model")
DIALOGUE = Path("models/minimind-factored")


def worker(arm):
    import torch
    from radial.story_runtime import load
    from radial.factored_minimind import FactoredMiniMind
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tic=time.perf_counter()
    if arm in ("micro","reference"):
        folder=MICRO if arm=="micro" else Path("docs/model")
        model,codec=load(folder)
        prefix=[256,*codec.encode(PROMPT)]
        eos=256
        def predict(x):return model.next_logp(x)[0]
    else:
        if arm=="teacher":
            from research.tenfold.evaluate import MiniMind
            whole=MiniMind()
            model,tok=whole.net,whole.codec
            def predict(x):return model(x,use_cache=False,logits_to_keep=1).logits[0,-1]
        else:
            model,tok=FactoredMiniMind.load(DIALOGUE)
            def predict(x):return model(x)[0,-1]
        prefix=[tok.bos_token_id,*tok.encode(PROMPT,add_special_tokens=False)]
        eos=tok.eos_token_id
    restore=time.perf_counter()-tic
    durations=[]; output=None
    with torch.inference_mode():
        for _ in range(6):
            seq=list(prefix)
            start=time.perf_counter()
            for _ in range(32):
                seq.append(int(predict(torch.tensor([seq])).argmax()))
            durations.append(time.perf_counter()-start)
            ids=seq[len(prefix):]
            if output is not None: assert ids==output
            output=ids
    return dict(parameters=sum(p.numel() for p in model.parameters()),initial_tokens=len(prefix),steps=32,
                restore_seconds=restore,first_seconds=durations[0],warm_seconds=durations[1:],
                warm_tokens_per_second=32/statistics.median(durations[1:]),first_eos=output.index(eos)+1 if eos in output else None,
                ids=output,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--worker")
    a=p.parse_args()
    if a.worker:
        print(json.dumps(worker(a.worker)));return
    out={}
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false")
    for arm in ("micro","reference","factored","teacher"):
        tic=time.perf_counter()
        s=subprocess.check_output([sys.executable,"-m","research.tenfold.serving","--worker",arm],env=env)
        out[arm]=json.loads(s); out[arm]["process_seconds_six_runs"]=time.perf_counter()-tic
    for arm,path in [("micro",MICRO),("reference",Path("docs/model")),("factored",DIALOGUE)]:
        out[arm]["asset_bytes"]={p.name:p.stat().st_size for p in path.iterdir() if p.is_file()}
    out["prompt"]=PROMPT
    out["timing"]="32 full-prefix greedy steps per pass, one warmup and five timed, no KV cache, fixed work including after EOS"
    from research.story.train import write
    write(Path("evidence/tenfold/cpu.json"),out)


if __name__=="__main__":
    main()
