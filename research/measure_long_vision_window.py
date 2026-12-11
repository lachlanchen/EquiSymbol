"""Sample two committed progress boundaries on the physical training board."""
import os
import sys
from research.vision_paths import ilm_root
import json
import subprocess
import time
from pathlib import Path
from research.long_vision_data import RUN, json_out


def board():
    runner=os.environ.get("ILM_NVML_RUNNER")
    cmd=([runner] if runner else [])+[sys.executable,"-m","scripts.measure_writer_energy","--gpu","1"]
    uuid=subprocess.check_output(["nvidia-smi","-i","1","--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    def sample():
        proc=subprocess.run(cmd,cwd=ilm_root(),capture_output=True,text=True,timeout=12)
        if proc.returncode: return None
        result=json.loads(proc.stdout)
        if result["uuid"]!=uuid: raise ValueError("Physical board changed")
        return result["millijoules"]
    return uuid,sample


def poll(after):
    for _ in range(6000):
        r=json.loads((RUN/"progress.json").read_bytes())
        if r["step"]>=after: return r
        time.sleep(.15)
    raise TimeoutError("No training progress boundary")


if __name__=="__main__":
    uuid,sample=board()
    current=json.loads((RUN/"progress.json").read_bytes())["step"]
    first=poll(current+16)
    start=time.time();a=sample()
    last=poll(first["step"]+128)
    b=sample();end=time.time()
    tokens=last["supervised_tokens"]-first["supervised_tokens"]
    examples=sum(last["domains"].values())-sum(first["domains"].values())
    joules=(b-a)/1000 if b is not None and a is not None and b>=a else None
    json_out(Path("evidence/multimodal/long-vision/throughput.json"),
             dict(board=uuid,first_step=first["step"],last_step=last["step"],begin_unix=start,end_unix=end,
                  elapsed_seconds=end-start,examples=examples,answer_tokens=tokens,examples_per_second=examples/(end-start),
                  answer_tokens_per_second=tokens/(end-start),total_board_joules=joules,energy_counter_mj=[a,b],
                  peak_tensor_bytes=last["peak_allocated"],scope="Whole shared board during training, includes any other residents. Answer tokens exclude prompt and image tokens. Poll interval 0.15 s."))
