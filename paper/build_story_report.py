"""Rebuild the single-GPU story study from its published weights and measurements."""
from io import BytesIO
import json
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image

ROOT=Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT/name).read_text())


def main():
    ext="evidence/extended/"
    fit=read(ext+"fit.json"); corpus=read(ext+"corpus.json"); scores=read(ext+"result.json")
    budget=read(ext+"capacity.json"); bfit=read(ext+"capacity-fit.json")
    other=read(ext+"external.json"); factors=read(ext+"factors.json")
    raw=read(ext+"test.json"); prior=read("evidence/story/result.json")
    parity=read(ext+"browser-parity.json")
    arms=[("radial","EquiSymbol"),("flat","Flat, same blocks"),("capacity","Flat, matched size"),
          ("qwen","Qwen3-0.6B"),("qwen_base","Qwen3-0.6B-Base"),("published_8m","TinyStories-8M")]
    ink="#1d332b"; green="#2a6249"; line="#bfcec4"; muted="#485d52"
    fonts=Path("/usr/share/fonts/truetype/dejavu")
    for alias,name in [("Serif","DejaVuSerif"),("SerifB","DejaVuSerif-Bold"),("Sans","DejaVuSans"),("SansB","DejaVuSans-Bold")]:
        pdfmetrics.registerFont(TTFont(alias,str(fonts/(name+".ttf"))))
    story=[]
    def para(text,size=10,space=8,font="Serif",leading=None,colour=ink):
        story.append(Paragraph(text,ParagraphStyle("p",fontName=font,fontSize=size,leading=leading or size*1.48,
                          textColor=colour,spaceAfter=space,allowWidows=0,allowOrphans=0)))
    def heading(text):
        para(text,21,13,"SerifB",26)
    def sub(text):
        para(text,12,5,"SansB",16,green)
    def table(rows,widths=None):
        style=[("FONTNAME",(0,0),(-1,0),"SansB"),("FONTNAME",(0,1),(-1,-1),"Sans"),
               ("TEXTCOLOR",(0,0),(-1,-1),colors.HexColor(ink)),("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e7eee8")),
               ("FONTSIZE",(0,0),(-1,-1),9),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
               ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("ALIGN",(1,0),(-1,-1),"RIGHT"),
               ("LINEBELOW",(0,-1),(-1,-1),.6,colors.HexColor(line))]
        t=Table(rows,colWidths=widths,hAlign="LEFT",repeatRows=1)
        t.setStyle(TableStyle(style));story.extend([t,Spacer(1,10)])
    def link(label,url):
        return f'<a href="{url}" color="{green}"><u>{label}</u></a>'
    def interval(v):
        return f'{v[0]:+.4f} to {v[1]:+.4f}'
    def bit(arm,domain):
        if arm=="capacity": return budget[domain]["external_bits_per_byte"]
        if arm in other["checks"]:return other["checks"][arm][domain]["external_bits_per_byte"]
        return scores[domain]["bits_per_byte"][arm]
    def ci(arm):
        if arm=="capacity":return budget["stories"]["ci"]
        if arm in other["checks"]:return other["checks"][arm]["stories"]["ci"]
        return scores["stories"]["paired"][arm]["ci"]
    def param(arm):
        if arm in fit["releases"]:return fit["releases"][arm]["parameters"]
        if arm=="capacity":return bfit["release"]["parameters"]
        if arm in other["checks"]:return other["checks"][arm]["parameters"]
        return other["parameters"][arm]
    def footer(c,doc):
        c.setFillColor(colors.HexColor(muted));c.setFont("Sans",8)
        c.drawString(46,29,"EquiSymbol    /    Single-GPU language modeling")
        c.drawRightString(A4[0]-46,29,str(doc.page))
    dest=ROOT/"paper/equisymbol-stories.pdf"
    doc=SimpleDocTemplate(str(dest),pagesize=A4,leftMargin=46,rightMargin=46,topMargin=40,bottomMargin=49,
             title="Equal symbol identities and English story prediction",author="EquiSymbol project")
    para("EQUISYMBOL   /   RESEARCH REPORT",9,9,"SansB",12,green)
    para("Equal symbol identities and English story prediction",25,10,"SerifB",31)
    para("Rongzhou Chen · December 2026",10,15,"Sans",14,muted)
    para(f"Can a compact output layer learn useful language when every symbol has the same neutral probability? "
         f"An eight-block model with {param('radial')/1e6:.2f} million parameters was trained from scratch on one GPU. "
         f"It used {bit('radial','stories'):.3f} bits per byte on 512 reserved English stories. "
         f"A conventional model matched to within 0.07% of its parameter count used {bit('capacity','stories'):.3f}. "
         f"The frozen, post-trained Qwen3-0.6B used {bit('qwen','stories'):.3f}. "
         f"On encyclopedia text the story-trained model used {bit('radial','wiki'):.3f} against Qwen’s {bit('qwen','wiki'):.3f}.")
    sub("Identical UTF-8 passages")
    table([["Model","Params (M)","Stories","Wikipedia"]]+[[name,f"{param(a)/1e6:.2f}",f"{bit(a,'stories'):.4f}",f"{bit(a,'wiki'):.4f}"] for a,name in arms],[193,90,87,91])
    para("Scores are negative log probabilities of the canonical token sequence divided by the number of source bytes. Lower values give better prediction. Models keep their own tokenizers. Wikipedia uses the first 512 UTF-8 bytes of 60 WikiText-2 validation articles, truncated at a codepoint boundary. This panel was used in earlier work.",9,10,"Sans",13,muted)
    sub("How close to a conventional head?")
    para(f"Paired 95% bootstrap intervals for EquiSymbol minus the same-block and matched-size flat models are "
         f"{interval(ci('flat'))} and {interval(ci('capacity'))} bits/byte. The prespecified practical margin is +0.05. "
         f"Against Qwen3-0.6B the interval is {interval(ci('qwen'))}. Intervals resample complete stories, "
         "with 10,000 draws. They describe text sampling at one training seed. Training-seed variability and human judgments of story quality remain open.")
    para(f"The compact model saved {bit('capacity','stories')-bit('radial','stories'):.4f} bits/byte against the size-matched flat head. With equal block capacity the flat model saved {bit('radial','stories')-bit('flat','stories'):.4f} bits/byte. Both scratch comparisons meet the stated margin. How the word table and Transformer divide the parameter budget matters for this result.")
    story.append(PageBreak())
    heading("What changed during training")
    para(f"The complete V2 GPT-4 TinyStories file yielded {corpus['training_stories']:,} distinct training stories after duplicate exclusion. "
         f"The original validation pool supplied the development and test stories. A training-only word/byte codec preserved UTF-8. "
         f"Each scratch arm saw {fit['trained_tokens_per_arm']:,} targets. Block order, AdamW schedule, batch size 32 and context length 256 were identical.")
    fig,ax=plt.subplots(figsize=(6.4,2.45),layout="constrained")
    for a,label,color in [("radial","EquiSymbol",green),("flat","Flat · same blocks","#ae512f"),("capacity","Flat · matched size","#506595")]:
        points=bfit["curve"] if a=="capacity" else fit["curve"]
        points=points[1:]
        ax.plot([r["step"]*8192/1e6 for r in points],[r["nats"] if a=="capacity" else r["development_nats"][a] for r in points],label=label,c=color,lw=1.6)
    ax.set(xlabel="Training targets (millions)",ylabel="Development nats/token")
    ax.spines[["top","right"]].set_visible(False);ax.legend(fontsize=8,frameon=False);ax.grid(axis="y",alpha=.2)
    png=BytesIO();fig.savefig(png,format="png",dpi=170);plt.close(fig);png.seek(0)
    story.append(Image(png,width=451,height=173));story.append(Spacer(1,9))
    para(f"Optimizer-step device time on the RTX 4090 D was {fit['gpu_seconds']['radial']/60:.2f} minutes for radial, "
         f"{fit['gpu_seconds']['flat']/60:.2f} for flat at the same block size, and {bfit['gpu_seconds']/60:.2f} for flat at matched size. "
         f"The alternating primary fit took {fit['active_seconds']/60:.2f} active elapsed minutes, including development checks and checkpointing. "
         "The two equal-width, eight-block primary models have 768-wide MLPs. The size-matched flat model uses width 416 in the MLPs.")
    sub("Where the prediction cost occurs")
    para("The compact model gives 1,024 frequent tokens direct exits. Each of 224 remaining exits selects one of 32 slots. A neutral group logit receives an offset of log(32), which gives all 8,192 symbols probability 1/8,192 at zero contextual scores. In a one-hot identity code each distinct pair is at distance √2. Learned embeddings can have different distances.")
    cats=["direct","group","conditional"]
    table([["Observed cost (bits/byte)","Direct exits","Tail selection","Tail slots"]]+
          [[name,*[f"{factors['arm'][a]['by_bits_per_byte'][k]:.4f}" for k in cats]] for a,name in arms[:2]],
          [166,82,107,104])
    para("The flat head is regrouped after prediction, so the three terms add to the original loss. Rerouting all IDs by a fixed permutation reproduced the complete conditional log probabilities on 16 real prefixes. The repository includes algebraic checks in Lean 4.19 and the raw token-cost replay.",9,5,"Sans",13,muted)
    story.append(PageBreak())
    heading("Can the model track a changed fact?")
    para("Each of 48 pairs changes which object has a color, who receives a coin, where a button ends up, or which item stays dry. The same two possible answers apply before and after the edit. The model can either score the supplied alternatives or generate a first word with no choices visible. Scores below require both members of the pair to be correct.")
    facts={**other["facts"],"capacity":budget["facts"]}
    table([["Model","Supplied pair / 48","Free pair / 48","Free words / 96"]]+
          [[name,str(facts[a]["scores"]["all"]["choice"]["both"]),str(facts[a]["scores"]["all"]["greedy"]["both"]),str(facts[a]["scores"]["all"]["greedy"]["individual"])] for a,name in arms if a in facts],
          [155,113,97,101])
    sub("Breakdown of EquiSymbol responses")
    table([["Source change","Supplied pair / 12","Free pair / 12"]]+
          [[task.capitalize(),str(facts["radial"]["scores"][task]["choice"]["both"]),str(facts["radial"]["scores"][task]["greedy"]["both"])] for task in ["color","recipient","destination","negation"]],
          [172,134,140])
    row=next((x for x in facts["radial"]["rows"] if any(not r["greedy_correct"] for r in x["rows"])),facts["radial"]["rows"][0])
    sub("A source-order example")
    for i,r in enumerate(row["rows"]):
        para(escape(row["contexts"][i]),10,2)
        para("Expected "+escape(row["answers"][i])+"  ·  First generated word "+escape(r["first_word"] or "(empty)"),9,9,"Sans",13,green)
    overlap=read(ext+"overlap.json")
    lengths=sorted(r["longest"] for r in overlap["rows"])
    para(f"An exact full-training search found a median longest verbatim span of {lengths[len(lengths)//2]} tokens per evaluation story. "
         f"{overlap['below_half']}/512 stories had a longest shared span shorter than half their length. The witnesses and the "
         "results of 192 brute-force checks are public. Semantic paraphrases are outside this test.",9,8,"Sans",13,muted)
    para("These authored prompts use 12 substitutions per pattern. The supplied score compares the probabilities of complete continuations including the final period. Free scoring reads the first generated word, allowing up to 12 tokens. A model can track a change yet produce a grammatical paraphrase that misses exact-word scoring. This diagnostic has no dialogue, instruction-following or human preference component.",9,6,"Sans",13,muted)
    story.append(PageBreak())
    heading("Reading the generated text")
    para("The first of four fixed prompts appears below. Each response was sampled without a reference answer or supplied choices. The excerpts give the first 34 whitespace-separated words of each continuation. All four prompts and uncensored outputs are archived. Sampling used temperature 0.8, seed 23, top 40 and a 100-token limit.")
    samples=raw["samples"]
    sub("Opening line")
    para(escape(samples["radial"][0]["prompt"]),13,11)
    for a,name in arms[:4]:
        rows=budget["samples"] if a=="capacity" else samples[a]
        ts=rows[0]["text"].split()
        para(name,9,2,"SansB",12,green)
        para(escape(" ".join(ts[:34])+(" …" if len(ts)>34 else "")),10,9)
    sub("Evidence and scope")
    para(f"In the first, smaller trial ({350000:,} stories), radial and flat used {prior['stories']['bits_per_byte']['radial']:.3f} and "
         f"{prior['stories']['bits_per_byte']['flat']:.3f} bits/byte. The larger experiment uses a different output layout, more data and a fresh test panel. "
         "A before–after comparison cannot isolate a single cause. The matched controls within each trial isolate the combined head design at their respective budgets. Published external checkpoints may have encountered related text. The frequency and quality of generated narratives beyond these samples have not been established.")
    para(f"The browser matched all 8,192 next-token probabilities against the released CPU checkpoint at six prompts, with maximum absolute error "
         f"{max(r['max_absolute_error'] for r in parity['rows']):.2g}. "
         +link("Playground","https://lachlan.lazying.art/EquiSymbol/")+" · "+link("Source, protocols and measurements","https://github.com/lachlanchen/EquiSymbol")+" · "+
         link("TinyStories, Eldan &amp; Li","https://arxiv.org/abs/2305.07759")+" · "+link("Adaptive softmax, Grave et al.","https://proceedings.mlr.press/v70/grave17a.html")+" · "+
         link("Qwen3-0.6B","https://huggingface.co/Qwen/Qwen3-0.6B")+" · "+link("TinyStories-8M","https://huggingface.co/roneneldan/TinyStories-8M"),9,1,"Sans",14,muted)
    doc.build(story,onFirstPage=footer,onLaterPages=footer)


if __name__=="__main__":
    main()
