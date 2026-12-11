"""Bind the final checkpoint assessments and choose the locally preferred chat state."""
from pathlib import Path

from research.native_dialogue_data import WORK
from research.native_glyph_data import RUN,put,read,sha
from research.native_transfer import capture,measure


def finish():
    result=read(WORK/"decision.json")
    base=RUN/"terminal"
    if not (base/"release.json").is_file():
        capture(read(RUN/"exit.json")["step"],base)
    for name,folder in (("base",base),("candidate",WORK/"terminal")):
        expected = result["parent" if name=="base" else "weights"]
        if read(folder/"release.json")["weights"]!=expected or sha(folder/"model.safetensors")!=expected:
            raise ValueError("The assessed conversation weights differ from the terminal checkpoint")
        dest=WORK/(name+"-transfer.json")
        if not dest.is_file():
            measure(folder,dest)
        assert read(dest)["weights"]==sha(folder/"model.safetensors")
    before,after=[read(WORK/(name+"-transfer.json"))["totals"] for name in ("base","candidate")]
    checks={task:after[task]["exact"]>=before[task]["exact"]-1 for task in ("unseen_font","duan_full","duan_partial")}
    for task in ("en-zh","zh-en"):
        checks[task]=after[task]["chrf"]>=before[task]["chrf"]-.02
    preferred="candidate" if result["conditional_loss_pass"] and all(checks.values()) else "base"
    put(WORK/"preferred.json",dict(preferred=preferred,parent=result["parent"],candidate=result["weights"],
        retention=checks,loss=result["by_domain"],base_transfer=sha(WORK/"base-transfer.json"),
        candidate_transfer=sha(WORK/"candidate-transfer.json"),decision=sha(WORK/"decision.json")))
    print("Native model comparison complete:",preferred,checks,flush=True)


if __name__=="__main__":
    finish()
