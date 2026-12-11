"""Replay the first new numeric question with the public adaptive CLI and native ink."""
import fcntl
import gzip
import json
from pathlib import Path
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


def character_example():
    """Replay the historical reader's first registered example with its two original views."""
    from research.score_formation_views import grade
    root = Path("evidence/multimodal/historical-glyph/natural-formation")
    first = read(root/"reservation.json")["cases"][0]
    old = read(root/"natural.json")
    images = Path(".local/multimodal/historical-glyph/formation-views")
    dest = OUT/"character"
    dest.mkdir(exist_ok=True)
    results = {}
    for view in ("full","missing"):
        control = next(r for r in old if r["head"]==first["head"] and r["view"]==view)
        image = images/(control["image"]+".png")
        assert sha(image)==control["image"] and control["prompt"]==first["prompt"]
        ink = dest/(view+"-ink.png")
        response = json.loads(subprocess.check_output([sys.executable,"-m","research.chat_long_vision",
              first["prompt"],"--architecture","bridge-adaptive","--image",str(image),"--device","cuda",
              "--limit","96","--ink",str(ink)],text=True))
        response["ink"] = sha(ink)
        facts = dict(kind="compound",semantic="辵",phonetic="虒",labels=["篆书"])
        results[view] = dict(source=sha(image),earlier=control["text"],earlier_stop=control["stop"],
                             new=response,automatic_grade=grade(facts,response))
    write(dest/"result.json",dict(head=first["head"],prompt=first["prompt"],results=results,
          original=sha(root/"natural.json"),gate=sha(GATE),scope="previously published example"))


if __name__ == "__main__":
    with gpu_lock().with_name("ilm_gpu"+os.environ["EQUISYMBOL_BENCH_GPU"]+".lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
        character_example()
