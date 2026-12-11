"""Collect the bilingual continuation and install its model only after measured retention."""
import fcntl
from pathlib import Path

from radial.native_glyph import ASSETS
from research.collect_native_release import copy_atomic
from research.native_parallel_data import PUBLIC,RUN,WORK,read,sha,write


def collect():
    if not (WORK/"selection.json").exists():
        return
    result=read(WORK/"selection.json");fit=read(WORK/"fit.json")
    if result["fit"]!=sha(WORK/"fit.json") or result["parent"]!=fit["parent"] or fit["weights"]!=result["weights"]:
        raise ValueError("Bilingual fit or selection changed")
    for name in ("parent","candidate"):
        filename=name+"-translations.jsonl.gz"
        if sha(WORK/filename)!=result["inference"][name]["answers"]:
            raise ValueError("Free translations differ")
        copy_atomic(WORK/filename,PUBLIC/filename)
    for name in ("fit.json","selection.json","candidate-transfer.json","article-answers.jsonl.gz","parent-general.json","candidate-general.json"):
        copy_atomic(WORK/name,PUBLIC/name)
    if result["qualified"]:
        directory=WORK/"terminal";info=read(directory/"release.json")
        if info["weights"]!=fit["weights"] or sha(directory/"model.safetensors")!=fit["weights"] or info["parent"]!=fit["parent"]:
            raise ValueError("Selected bilingual weights differ")
        copy_atomic(directory/"model.safetensors",ASSETS/"model.safetensors")
        write(ASSETS/"release.json",dict(**info,stage="parallel",selection=sha(PUBLIC/"selection.json"),tokenizer=sha(ASSETS/"tokenizer.json")))

    from research.collect_native_midpoint import collect as collect_midpoint
    collect_midpoint()


if __name__=="__main__":
    with (RUN/"collection.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        collect()
