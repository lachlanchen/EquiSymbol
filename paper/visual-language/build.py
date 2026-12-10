"""Rebuild both articles from the completed single-GPU comparison and original pixels."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAPER=Path(__file__).resolve().parent
REPO=PAPER.parents[1]
sys.path.insert(0,str(REPO))
PUBLIC=REPO/"evidence/multimodal"
DOMAINS={"chart":"Charts","science":"Illustrated science","translation":"Translation",
         "dialogue_en":"English dialogue","dialogue_zh":"Chinese dialogue"}


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired(a,b,field):
    if [r["group"] for r in a]!=[r["group"] for r in b]:
        raise ValueError("Paired sources disagree")
    return np.array([float(x[field])-float(y[field]) for x,y in zip(a,b)])


def bootstrap(groups):
    # Give each domain equal probability, keep all comparisons source-paired.
    rng=np.random.Generator(np.random.PCG64(20261211))
    draws=[]
    for values in groups:
        ix=rng.integers(0,len(values),(10000,len(values)))
        draws.append(values[ix].mean(axis=1))
    dist=np.mean(draws,axis=0)
    return [float(np.mean([v.mean() for v in groups])),*np.quantile(dist,[.025,.975]).tolist()]


def compare(fit,control,printed_fit,printed_control):
    def diff(domain,field):
        return paired(*[[r for r in rec["rows"] if r["task"]==domain] for rec in (fit,control)],field)
    return dict(macro_bits=bootstrap([diff(k,"bits_per_token") for k in DOMAINS]),
                typed_f2=bootstrap([diff("translation","score")]),
                printed_f2=bootstrap([paired(printed_fit["rows"],printed_control["rows"],"score")]),
                visual_accuracy=bootstrap([diff(k,"score") for k in ("chart","science")]))


def example(directory,printed):
    row=printed["rows"][0]
    receipt=directory/"specimens"/row["predicted_ink"]
    if sha(receipt)!=row["predicted_ink_sha"]:
        raise ValueError("Changed predicted shape image")
    # The first eight unaltered 16 x 32 pixel cells occur on the first output line.
    emitted=row["output"]["ids"][:8]
    with Image.open(receipt) as img:
        pixels=img.convert("L").crop((0,0,32*len(emitted),16))
    with np.load(REPO/"models/vision-chat/alphabet.npz",allow_pickle=False) as data:
        atlas=np.hstack([255-data["tiles"][idx] for idx in emitted])
    out=Image.new("RGB",(1050,219),"white")
    d=ImageDraw.Draw(out)
    regular=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",19)
    bold=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",19)
    d.text((9,8),"First pictured translation in the held test set",font=bold,fill="black")
    for y,label,strip in ((54,"Predicted ink",pixels),(132,"Emitted token tiles",Image.fromarray(atlas))):
        d.text((9,y+17),label,font=regular,fill="black")
        out.paste(strip.resize((strip.width*3,strip.height*3),Image.Resampling.NEAREST),(235,y))
    for k in range(len(emitted)):
        d.text((236+96*k,185),str(k+1),font=regular,fill="black")
    out.save(PAPER/"next-token-ink.png")


def build():
    data=load(PUBLIC/"data.json")
    directory=PUBLIC/"rounds"/data["train"]["sha256"]
    result=load(directory/"result.json")
    base,fit,disabled=(load(directory/f) for f in ("test-before.json","test-after.json","test-without-shape-conditioning.json"))
    pb,pf=(load(directory/f) for f in ("printed-before.json","printed-after.json"))
    control_path=PUBLIC/"attention-control"
    control=load(control_path/"test.json")
    conventional=load(control_path/"result.json")
    pc=load(control_path/"printed.json")
    if result["trainable_parameters"]!=888497 or data["train"]["n"]!=result["rows"]:
        raise ValueError("Manuscript cohort or architecture changed")
    if conventional["bindings"]["primary_fit"]!=sha(directory/"result.json"):
        raise ValueError("Unmatched conventional run")
    for f,digest in conventional["files"].items():
        if sha(control_path/f)!=digest:
            raise ValueError("Changed attention control responses")
    names={"trainrows":f'{result["rows"]:,}',"printedbase":f'{pb["mean_chrf"]:.3f}',
           "printedfit":f'{pf["mean_chrf"]:.3f}',"gpuh":f'{result["training_seconds"]/3600:.3f}',
           "peak":f'{result["peak_allocated"]/2**30:.2f}'}
    macros=[chr(92)+"newcommand{"+chr(92)+k+"}{"+v+"}" for k,v in names.items()]
    (PAPER/"measurements.tex").write_text("\n".join(macros)+"\n")
    table=[r"\begin{center}\small\begin{tabular}{lrrrr}\toprule",
           r"Test domain & Original & Optical & Attention only & Shapes off\\\midrule"]
    for k,name in DOMAINS.items():
        nums=[v["domains"][k]["bits"] for v in (base,fit,control,disabled)]
        table.append(name+" & "+" & ".join(f"{x:.3f}" for x in nums)+r"\\")
    (PAPER/"summarytable.tex").write_text("\n".join(table+[r"\bottomrule\end{tabular}\end{center}",
        "Mean reference bits per token, averaged over the 24 held sources in each domain. Shapes off disables the input and output optical contributions after training."])+"\n")
    contrasts=compare(fit,control,pf,pc)
    parity=dict(loss=bool(contrasts["macro_bits"][2]<=.05),
                pictured_translation=bool(contrasts["printed_f2"][1]>=-.03),
                visual_answers=bool(contrasts["visual_accuracy"][1]>=-1/48))
    tied=all(parity.values())
    def ci(metric):
        est,lo,hi=contrasts[metric]
        return f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    def hits(model,k):
        return int(model["domains"][k]["free_score_sum"])
    def iou(model):
        return sum(r["raster_counts"][0] for r in model["rows"])/sum(r["raster_counts"][1] for r in model["rows"])
    def swap(model,task):
        return sum(r["swapped_score"] for r in model["rows"] if r["task"]==task)
    figure=r"""\begin{figure}[ht]\centering
\includegraphics[width=\linewidth]{next-token-ink.png}
\caption{The first eight generated decisions on the first held pictured translation. The upper strip shows independent predictions before token selection. The lower strip displays the atlas tiles for the actual emitted IDs in the same positions. A tokenizer piece can have an empty tile.} \end{figure}"""
    txt=[f"The optical update gave {hits(fit,'chart')}/24 correct chart answers and {hits(fit,'science')}/24 correct science answers. Exchanging the images within each domain gave {swap(fit,'chart')}/24 and {swap(fit,'science')}/24. Conventional attention adaptation gave {hits(control,'chart')}/24 and {hits(control,'science')}/24 on the intact images.",
         f"The optical minus conventional difference in macro reference bits per token was {ci('macro_bits')}. Mean differences in translation F2 were {ci('typed_f2')} for typed and {ci('printed_f2')} for pictured sentences. The paired intervals use 10,000 source resamples within domain. The update changed next-shape intersection-over-union from {iou(base):.3f} to {iou(fit):.3f} over visible tokens at supplied reference prefixes.",
         figure,
         f"On the same {result['targets']:,} supervised tokens, the optical and conventional fits took {result['training_seconds']/60:.1f} and {conventional['training_seconds']/60:.1f} minutes. Peak allocated memory over the full optical run and the conventional optimization interval was {result['peak_allocated']/2**30:.2f} and {conventional['peak_allocated']/2**30:.2f} GiB, respectively. "]
    txt.append("The three registered near-parity bounds "+("were satisfied." if tied else "were not jointly satisfied.")+f" The optical minus conventional visual answer accuracy difference was {ci('visual_accuracy')}.")
    if result.get("training_board_kwh") is not None and conventional.get("training_board_kwh") is not None:
        txt[-1]+=f"The GPU board meter recorded {result['training_board_kwh']:.3f} and {conventional['training_board_kwh']:.3f} kWh over the corresponding optimization intervals."
    txt.append("The original development rule "+("accepted this optical update for serving." if result["decision"]["accepted"] else "retained the preceding serving checkpoint."))
    transfer=load(PUBLIC/"transfer/result.json")["models"]
    for key,label in (("original","The original checkpoint"),("first_update","The optical update"),("serving","The checkpoint served after the additional book material")):
        m=transfer[key]; by=m["both_orders"]
        txt.append(f"{label} answered both orders of {by['eng_Latn']}/64 English and {by['zho_Hans']}/64 Chinese reading questions correctly. It reproduced {m['seal_entries']}/32 complete previously withheld seal dictionary entries and required {m['wiki_mean_bits']:.3f} mean bits per token on continuations of 32 withheld Wikipedia articles.")
    if not (PUBLIC/"free-ink.json").is_file():
        subprocess.run([sys.executable,"-m","research.vision_free_ink"],cwd=REPO,check=True)
    ink=load(PUBLIC/"free-ink.json")
    txt.append(f"On the first two pictured translations, nearest-neighbour reading of the raw pixel predictions recovered {ink['after']['hits']}/{ink['after']['visible']} visible emitted token IDs after adaptation, counting all exact minimum-distance ties. Before adaptation it recovered {ink['before']['hits']}/{ink['before']['visible']}. The text answer is decoded from the lexical IDs.")
    inkpath=PUBLIC/"transfer/first_update.json"
    calibration=load(inkpath)["ink"]
    txt.append(f"Across {calibration['visible_tokens']:,} visible teacher-forced tokens, subtracting the analytic foreground-weight logit offset changed unweighted pixel loss from {calibration['raw']['bits_per_pixel']:.3f} to {calibration['corrected']['bits_per_pixel']:.3f} bits per pixel. The token distribution and emitted text used the original motor scores.")
    cluster=PUBLIC/"readout-cost.json"
    if cluster.exists():
        measurement=load(cluster)
        successful=[r for r in measurement["rows"] if r["status"]=="complete"]
        if successful:
            speed=[r["full_over_answer"] for r in successful]
            drift=max(r["relative_l2_gradient"] for r in successful)
            txt.append(f"Projecting only supervised answer states changed median forward-and-backward time by a full-to-restricted ratio of {min(speed):.2f} to {max(speed):.2f} across {len(successful)} matched training requests. The largest relative gradient difference under BF16 computation was {drift:.4f}. Input preprocessing was excluded from both timings.")
    example(directory,pf)
    (PAPER/"resultparagraph.tex").write_text("\n\n".join(txt)+"\n")
    scratch=REPO/".local/multimodal/paper-build"
    scratch.mkdir(parents=True,exist_ok=True)
    for name in ("nature","neurips"):
        cmd=["pdflatex","-halt-on-error","-interaction=nonstopmode",f"-output-directory={scratch}",name+".tex"]
        for _ in range(2):
            with (scratch/(name+"-stdout.txt")).open("w") as log:
                subprocess.run(cmd,cwd=PAPER,stdout=log,stderr=subprocess.STDOUT,check=True)
        log=(scratch/(name+".log")).read_text(errors="replace")
        if "undefined references" in log or "undefined citations" in log:
            raise RuntimeError("Unresolved manuscript reference")
        shutil.copyfile(scratch/(name+".pdf"),PAPER/(name+".pdf"))
    evidence=dict(round_one=sha(directory/"result.json"),attention_control=sha(control_path/"result.json"),
                  transfer=sha(PUBLIC/"transfer/result.json"),optical_minus_attention=contrasts,near_parity=parity,all_near_parity=tied,
                  files={f:sha(PAPER/f) for f in ("nature.pdf","neurips.pdf","next-token-ink.png")})
    (PAPER/"evidence.json").write_text(json.dumps(evidence,indent=2)+"\n")


if __name__=="__main__":
    build()
