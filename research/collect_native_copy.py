"""Publish the reader's measurements and install the checkpoint that passed the controls."""
import fcntl

from radial.native_glyph import ASSETS
from research.native_copy_data import WORK, PUBLIC, RUN, read, sha, write


def collect_reader():
    from research.collect_native_release import copy_atomic
    selected=WORK/"selection.json"
    stage_two=PUBLIC.parent/"terminal/training.json"
    if not selected.exists() or not stage_two.exists():
        return
    result=read(selected)
    if result["parent"]!=read(stage_two)["selected_weights"] or sha(WORK/"fit.json")!=result["fit"]:
        raise ValueError("Reader is bound to another training run")
    for name in ("fit.json","parent-answers.jsonl.gz","reader-answers.jsonl.gz","reader-transfer.json","selection.json"):
        copy_atomic(WORK/name,PUBLIC/name)
    for arm in ("parent","reader"):
        if sha(PUBLIC/(arm+"-answers.jsonl.gz"))!=result["outputs"][arm]["answers"]:
            raise ValueError("Reader output evidence changed")
    if not result["qualified"]:
        return
    directory=WORK/"terminal"
    release=read(directory/"release.json")
    if sha(directory/"model.safetensors")!=result["weights"] or release["weights"]!=result["weights"] or release["parent"]!=result["parent"]:
        raise ValueError("Reader release differs")
    copy_atomic(directory/"model.safetensors",ASSETS/"model.safetensors")
    write(ASSETS/"release.json",dict(**release,stage="source-copy",selection=sha(selected),tokenizer=sha(ASSETS/"tokenizer.json")))
    external=WORK/"public-qa"
    if (external/"exposure-scores.json").exists():
        qa=read(external/"result.json")
        if qa["weights"]!=result["weights"] or qa["answers"]!=sha(external/"answers.jsonl.gz"):
            raise ValueError("Reader general QA binding differs")
        for f in ("result.json","answers.jsonl.gz","exposure-scores.json"):
            copy_atomic(external/f,PUBLIC/"public-qa"/f)


if __name__=="__main__":
    from research.collect_native_parallel import collect as collect_parallel
    with (RUN/"collection.lock").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        collect_reader()
        collect_parallel()
