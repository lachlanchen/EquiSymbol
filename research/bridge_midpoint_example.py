"""Run the first reserved numeric picture through the package's ordinary CLI."""
import fcntl
import gzip
import json
import os
import subprocess
import sys

from PIL import Image
from research.public_qa_data import sha, write
from research.table_reasoning_data import ROOT as TABLE
from research.vision_bridge_midpoint import OUT, WEIGHT, sources
from research.vision_bridge_data import read
from research.vision_paths import gpu_lock


def run():
    first=sources()["math"][0]
    freeze=read(OUT/"freeze.json")
    archive=OUT/"midpoint.json.gz"
    assert sha(archive)==freeze["arms"]["midpoint"]["sha256"]
    original=json.loads(gzip.decompress(archive.read_bytes()))["math"][0]
    dest=OUT/"demo"
    dest.mkdir(exist_ok=True)
    src=dest/"input.png"
    src.write_bytes((TABLE/"pages"/(first["page"]+".png")).read_bytes())
    assert sha(src)==original["page"]==first["page"]
    command=[sys.executable,"-m","research.chat_long_vision",first["question"],"--architecture","bridge-midpoint",
             "--device","cuda","--image",str(src),"--limit","512","--ink",str(dest/"output.png")]
    response=json.loads(subprocess.check_output(command,text=True))
    assert response["visual_strength"]==.5 and response["checkpoint"]==sha(WEIGHT)
    count=len(response["ids"])
    with Image.open(dest/"output.png") as ink:
        assert ink.size==(32*min(24,count),16*((count+23)//24))
    write(dest/"reply.json",dict(**response,source=first["page"],id=first["id"],question=first["question"],
          reference=first["answer"],same_batch_ids=response["ids"]==original["ids"],ink_sha256=sha(dest/"output.png")))


if __name__=="__main__":
    with gpu_lock().with_name("ilm_gpu"+os.environ["EQUISYMBOL_BENCH_GPU"]+".lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
