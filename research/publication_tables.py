"""Render manuscript tables and a figure from archived predictions."""
import json
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT=Path("evidence/parity")
QA=Path("evidence/reading")
PAPER=Path("paper")
DOMAINS={"python":"Python 2k","wiki":"English 2k","wiki8192":"English 8k","wiki32768":"English 32k"}


def load(path):return json.loads(path.read_text())


def run():
    fig,(ax,bx)=plt.subplots(1,2,figsize=(8.7,3.15),gridspec_kw={"width_ratios":[1.1,1]})
    colors=["#196c84","#ae542a"]
    scratch=[]
    cache=[]
    for i,(domain,label) in enumerate(DOMAINS.items()):
        data=load(OUT/f"{domain}-external.json")
        cand=data["candidate"]
        for j,endpoint in enumerate(("updates","time")):
            rep=data["report"][endpoint]
            c=rep["comparisons"]["flat"]
            val=c["ratio"]; a,b=c["ci"]
            ax.errorbar(val,i+.18*(j-.5),xerr=[[val-a],[b-val]],fmt=("o","s")[j],color=colors[j],capsize=3,
              label=("1,000 updates","12 seconds")[j] if i==0 else None,markersize=4.5)
            fmt=lambda comp:f'{comp["ratio"]:.3f} [{comp["ci"][0]:.3f}, {comp["ci"][1]:.3f}]'
            rr=rep["perplexity"]
            scratch.append([label,("1,000","12 s")[j],f'{rr[cand]:.2f}',f'{rr["flat"]:.2f}',fmt(c),
                            f'{rep["comparisons"]["standard"]["ratio"]:.3f}',f'{rep["comparisons"]["adaptive"]["ratio"]:.3f}'])
            cache.append([label,("1,000","12 s")[j],fmt(rep["online"][cand+"+cache vs flat"]),
                fmt(rep["online"][cand+"+cache vs flat+cache"]),fmt(rep["online"]["two-model vs flat+cache"])])
    ax.axvline(1,color="#3a4448",linewidth=.8)
    ax.axvline(1.01,color="#3a4448",ls=":",linewidth=1)
    ax.set_yticks(range(4),DOMAINS.values());ax.invert_yaxis()
    ax.set_xlabel("Radial / tied-flat perplexity");ax.set_title("a   External document prediction",loc="left",fontsize=10)
    ax.legend(fontsize=8,loc="best",frameon=False)
    modes=["base","fixed","lowrank","radial"]
    main=load(QA/"squad.json")["summary"]
    labels=["Base","Fixed","Rank one","Radial"]
    for j,kind in enumerate(("exact","f1")):
        bx.bar(np.arange(4)+(j-.5)*.35,[main["arms"][m][kind]*100 for m in modes],width=.35,color=colors[j],label=("Exact","Token F1")[j])
    bx.set_xticks(range(4),labels);bx.set_ylim(0,100);bx.set_ylabel("Score (%)")
    bx.legend(frameon=False,fontsize=8);bx.set_title("b   Generated passage answers",loc="left",fontsize=10)
    for axes in (ax,bx):
        axes.spines[["top","right"]].set_visible(False);axes.tick_params(labelsize=8)
    fig.tight_layout();fig.savefig(PAPER/"radial-comparison.pdf");plt.close(fig)
    def table(name,rows):
        (PAPER/(name+".tex")).write_text("\n".join(" & ".join(row)+r" \\" for row in rows)+"\n")
    table("radial-comparison-rows",scratch);table("radial-cache-rows",cache)
    task=[]
    for m,label in zip(modes,labels):
        item=main["arms"][m]
        en,zh=[load(QA/(lang+".json"))["summary"]["arms"][m] for lang in ("english","chinese")]
        task.append([label,str(round(item["exact"]*main["questions"])),f'{item["f1"]*100:.1f}',str(item["caps"]),str(en["both"]),str(zh["both"])])
    table("radial-reading-rows",task)
    resources=[]
    for domain,label in DOMAINS.items():
        cand=load(OUT/f"{domain}-external.json")["candidate"]
        stats=[]
        for mode in (cand,"flat"):
            fits=[load(OUT/f"fit-{domain}-{s}-{mode}.json") for s in (101,202,303)]
            stats.extend([str(fits[0]["parameters"]),f'{mean(f["endpoints"]["updates"]["seconds"] for f in fits):.2f}'])
        resources.append([label,*stats])
    table("radial-resource-rows",resources)


if __name__=="__main__":run()
