"""Preserve the fresh-panel evaluation and install the native midpoint if qualified."""
from pathlib import Path

from radial.native_glyph import ASSETS
from research.collect_native_release import copy_atomic
from research.native_midpoint_data import PUBLIC, WORK, PRIOR, RUN, read, sha, write


def collect():
    path=WORK/"selection.json"
    if not path.exists():
        return
    result=read(path);fit=read(WORK/"fit.json");prior=read(PRIOR/"selection.json")
    if result["weights"]!=fit["weights"] or result["fit"]!=sha(WORK/"fit.json") or result["data"]!=sha(PUBLIC/"data.json"):
        raise ValueError("Midpoint selection bindings differ")
    if fit["bilingual"]!=prior["weights"] or fit["parent"]!=prior["parent"] or fit["coefficient"]!=.5:
        raise ValueError("Midpoint sources differ")
    for arm in ("parent","midpoint"):
        name=arm+"-translations.jsonl.gz"
        if sha(WORK/name)!=result["inference"][arm]["answers"]:
            raise ValueError("Fresh translation answers differ")
        copy_atomic(WORK/name,PUBLIC/name)
    if sha(WORK/"transfer.json")!=result["visual"] or sha(WORK/"article-answers.jsonl.gz")!=result["article_replies"]["answers"]:
        raise ValueError("Reading outputs differ")
    for name in ("selection.json","fit.json","general.json","transfer.json","article-answers.jsonl.gz"):
        copy_atomic(WORK/name,PUBLIC/name)
    if result["qualified"]:
        folder=WORK/"terminal";info=read(folder/"release.json")
        if info["weights"]!=result["weights"] or sha(folder/"model.safetensors")!=result["weights"]:
            raise ValueError("Midpoint state differs")
        copy_atomic(folder/"model.safetensors",ASSETS/"model.safetensors")
        write(ASSETS/"release.json",dict(**info,stage="balanced",selection=sha(path),tokenizer=sha(ASSETS/"tokenizer.json")))
