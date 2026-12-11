"""Replay the first new numeric question with the public adaptive CLI and native ink."""
import fcntl
import gzip
import json
import os
import subprocess
import sys

from PIL import Image

from radial.visual_strength import GATE, PictureGate
from research.public_qa_data import sha, write
from research.table_reasoning_data import ROOT as TABLE
from research.vision_bridge_data import read
from research.vision_bridge_midpoint import WEIGHT
from research.vision_paths import gpu_lock
from research.visual_strength_data import OUT, sources


def main():
    case = sources("held")["math"][0]
    archive = OUT/"held-adaptive.json.gz"
    assert sha(archive) == read(OUT/"held-freeze.json")["arms"]["adaptive"]["sha256"]
    archived = json.loads(gzip.decompress(archive.read_bytes()))["math"][0][0]
    dest = OUT/"demo"
    dest.mkdir(exist_ok=True)
    picture = dest/"input.png"
    picture.write_bytes((TABLE/"pages"/(case["page"]+".png")).read_bytes())
    assert sha(picture) == case["page"] == archived["page"]
    with Image.open(picture) as im:
        scale = PictureGate().choose([im])
    def call(mode):
        return json.loads(subprocess.check_output([sys.executable,"-m","research.chat_long_vision",
            case["question"],"--architecture",mode,"--image",str(picture),"--device","cuda","--limit","512",
            "--ink",str(dest/(mode+".png"))],text=True))
    output = call("bridge-adaptive")
    comparator = "bridge" if scale == 1 else "bridge-midpoint"
    static = call(comparator)
    assert output["visual_strength"] == scale and output["checkpoint"] == sha(WEIGHT)
    assert output == static and sha(dest/"bridge-adaptive.png") == sha(dest/(comparator+".png"))
    (dest/(comparator+".png")).unlink()
    with Image.open(dest/"bridge-adaptive.png") as ink:
        n = len(output["ids"])
        assert ink.size == (32*min(24,n),16*((n+23)//24))
    write(dest/"reply.json", dict(**output,question=case["question"],id=case["id"],source=case["page"],
          reference=case["answer"],gate=sha(GATE),same_singleton_control=True,
          same_batched_tokens=output["ids"] == archived["ids"],ink=sha(dest/"bridge-adaptive.png")))


if __name__ == "__main__":
    with gpu_lock().with_name("ilm_gpu"+os.environ["EQUISYMBOL_BENCH_GPU"]+".lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
