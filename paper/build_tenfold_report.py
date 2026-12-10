"""Typeset the two matched studies from their signed scores and original samples."""
import json
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, PageBreak, Spacer, Image

ROOT=Path(__file__).resolve().parents[1]
def read(path):
    return json.loads((ROOT/path).read_text())

def main():
    s="evidence/tenfold/"; d="evidence/tenfold-dialogue/"
    a=read(s+"result.json"); obs=read(s+"measurements.json"); b=read(d+"result.json"); original=read(d+"measurements.json")
    run=read(d+"fit.json"); cpu=read(s+"cpu.json"); di=read(s+"distributions.json")["means"]["conditioned"]
    win=a["selected"]; m=a["models"]; sel=m[win]; base=m["reference"]
    fits={k:read(s+k+"-fit.json") for k in ("scratch","scratch2","scratch3","flat","extra","distill")}
    teacher=run["teacher_parameters"]; tiny=run["final"]["parameters"]; own=obs["arms"][win]["parameters"]
    feat=obs["arms"]["reference"]["parameters"]
    navy="#183348"; teal="#007A79"; gray="#465565"
    def style(name,size,leading,color=navy,**kw):
        return ParagraphStyle(name,fontName="Helvetica",fontSize=size,leading=leading,textColor=colors.HexColor(color),spaceAfter=6,**kw)
    title=style("Title",24,27)
    section=style("Section",17,21); sub=style("Sub",11,15,teal); body=style("Body",9.5,13); small=style("Small",8.4,11,gray)
    quote=style("Quote",9,12,navy,leftIndent=9,rightIndent=6)
    flow=[]
    def p(text,sty=body):flow.append(Paragraph(text,sty))
    def heading(text):p(text,section)
    def table(headers,rows,widths):
        st=style("cell",8.15,10.8)
        cells=[[Paragraph("<b>"+escape(str(c))+"</b>",st) for c in headers]]
        cells.extend([Paragraph(escape(str(c)),st) for c in row] for row in rows)
        t=Table(cells,colWidths=widths,repeatRows=1,hAlign="LEFT")
        t.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F0F5F5")]),("BACKGROUND",(0,0),(-1,0),colors.HexColor("#D9E9E6")),("LINEBELOW",(0,0),(-1,0),.6,colors.HexColor(teal)),("LEFTPADDING",(0,0),(-1,-1),5),("RIGHTPADDING",(0,0),(-1,-1),4),("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),3)]))
        flow.extend([t,Spacer(1,8)])
    def interval(rec,n=3):
        return f"{rec['delta']:+.{n}f} [{rec['ci'][0]:+.{n}f}, {rec['ci'][1]:+.{n}f}]"
    def sample(s,limit=70):
        words=s.split()
        return escape(" ".join(words[:limit]))+(" …" if len(words)>limit else "")
    def plot(fig,w=463,h=185):
        buf=BytesIO();fig.savefig(buf,format="png",dpi=160,bbox_inches="tight",facecolor="white");plt.close(fig);buf.seek(0)
        img=Image(buf);img._restrictSize(w,h);flow.append(img);flow.append(Spacer(1,5))
    def label(k):
        return {"reference":"EquiSymbol reference","largeflat":"Dense, same original blocks","capacity":"Dense, matched original size","minimind":"MiniMind-3 full-SFT","scratch":"Micro, seed 1","scratch2":"Micro, seed 2","scratch3":"Micro, seed 3","flat":"Micro, factorized flat","extra":"Micro, extra hard labels","distill":"Micro, extra distillation"}[k]
    p("Single-GPU language modeling",sub)
    p("What survives a tenfold parameter reduction?",title)
    p("A shared-depth story model and a low-rank bilingual dialogue model",sub)
    p(f"Two experiments measure a tenfold constraint on the entire independently deployable network. A {own:,}-parameter English story model uses two causal blocks six times. A separate {tiny:,}-parameter model factors the projections of a {teacher:,}-parameter MiniMind-3 dialogue teacher. We evaluate source likelihood and free answers separately, and publish successful and failed cases from each comparison.")
    p(f"<b>Results.</b> On {a['n_stories']} new TinyStories documents the development-selected story model used {sel['stories']['bits_per_byte']:.4f} bits per byte, versus {base['stories']['bits_per_byte']:.4f} for its reference. The paired excess was {interval(sel['stories'])}. Free responses recovered both members of {sel['facts']['all']['greedy']['both']}/48 counterfactual pairs versus {base['facts']['all']['greedy']['both']}/48. The recovered MiniMind answered both members of {b['models']['final']['zh']['exact_pairs']}/32 Chinese and {b['models']['final']['en']['exact_pairs']}/32 English pairs under a strict complete-answer score.")
    ledger=read("evidence/tenfold-ledger/result.json")["levels"]
    familiar=sum(ledger["familiar"]["counts"]["small"].values())
    changed=sum(ledger["unseen"]["counts"]["small"].values())
    p(f"In a subsequent registered adaptation, the two models both answered both sides of {familiar}/384 pairs in a trained record format with new entity combinations. With unseen wording the small model reached {changed}/384 versus 384/384. The confidence interval crossed the prespecified five-percentage-point noninferiority margin. The parameter saving can preserve useful structured behavior while broader language quality still declines.")
    heading("Parameter budgets and primary endpoints")
    table(["Study","Reference","Student","Reduction","Evidence"],[
        ["English story writing",f"{feat:,}",f"{own:,}",f"{feat/own:.2f}×","512 held stories, 48 paired facts"],
        ["Bilingual dialogue",f"{teacher:,}",f"{tiny:,}",f"{teacher/tiny:.2f}×","128 held replies, 64 paired questions"]],[110,75,71,64,145])
    p("Each model must fit within one tenth of its own reference's learned scalars. The story study requires a 95% paired-interval upper bound of +0.010 bits/byte or less and a lower bound of −5 percentage points or better on both-correct free answers. The dialogue study applies both criteria per language plus at least 50% correct pairs. All intervals resample documents or complete question pairs (10,000 replicates).")
    p("Domain and model access matter. The story model learns English continuations from synthetic books. MiniMind already received multilingual pretraining and instruction tuning. A raw story opening and a templated user message exercise different interfaces. The same-domain study and the direct MiniMind compression each compare like interfaces.",small)
    flow.append(PageBreak())
    heading("English story learning")
    p("After excluding all validation stories and deduplicating by normalized source text, the full training corpus contains 2,717,494 stories. The original 8,192-symbol training-only codec is fixed. Each scratch fit sees 536,870,912 next-symbol targets in the same order. The micro model has width 192, three attention heads, two independent feed-forward/attention blocks, six applications and learned depth embeddings. The head emits 1,024 common leaves directly and splits 224 remaining groups into 32 leaves each.")
    rows=[]
    for k in ("reference","largeflat","capacity","minimind","scratch","scratch2","scratch3","flat","extra","distill"):
        z=m[k]; probs=z["facts"]["all"]
        rows.append([label(k),f"{obs['arms'][k]['parameters']/1e6:.3f}",f"{z['stories']['bits_per_byte']:.4f}",f"{z['wiki']['bits_per_byte']:.3f}",f"{probs['choice']['both']}/48",f"{probs['greedy']['both']}/48"])
    table(["Checkpoint","M params","Story BPB","Wiki BPB","Choice pair","Free pair"],rows,[145,60,65,67,65,65])
    seed_losses=[m[k]["stories"]["bits_per_byte"] for k in ("scratch","scratch2","scratch3")]
    p(f"Across the three independent scratch initializations the held story loss ranged from {min(seed_losses):.4f} to {max(seed_losses):.4f} bits per byte. The same training blocks were used in all three. The matched flat comparison has one seed.",small)
    p(f"Selection used only development loss among the first scratch seed and its two 134,217,728-target continuations. The selected checkpoint was <b>{label(win)}</b>. For the first scratch seed, {fits['scratch']['seconds']/60:.2f} minutes elapsed in the training loop, including development and checkpointing. Peak allocator use was {fits['scratch']['peak']/2**20:.1f} MiB. This timing excludes corpus preparation and the separate comparison fits.")
    fig,ax=plt.subplots(figsize=(7,2.45))
    for k,c in [("scratch",teal),("scratch2","#75a6a8"),("scratch3","#97bdbc"),("flat","#b04a39")]:
        cur=fits[k]["curve"][1:]
        ax.plot([z["step"]*8192/1e6 for z in cur],[z["nats"] for z in cur],label=label(k),color=c,lw=1.5)
    ax.set(xlabel="Training targets (millions)",ylabel="Development nats / token")
    ax.legend(fontsize=7,frameon=False,ncol=2);ax.grid(alpha=.2);plot(fig)
    flow.append(PageBreak())
    heading("Free answers and distributional change")
    p("Each member of a fact pair changes the correct next word. A forced choice compares the two supplied answer continuations, including their terminating period. Free recall uses the first greedy word. The gate requires both counterfactuals to be correct. The same 48 pairs represent four sentence constructions, which limits the coverage of the paired interval.")
    rows=[]
    for task in sorted(k for k in sel["facts"] if k!="all"):
        x=sel["facts"][task]; y=base["facts"][task]
        rows.append([task,str(x["pairs"]),str(x["greedy"]["both"]),str(y["greedy"]["both"]),str(x["choice"]["both"]),str(y["choice"]["both"])])
    table(["Construction","Pairs","Micro free","Ref. free","Micro choice","Ref. choice"],rows,[110,52,74,74,79,76])
    p(f"Student minus reference on both-correct free pairs: {interval(sel['free_pairs'])} (fraction of pairs). On {a['n_wiki']} WikiText-2 test prefixes the excess was {interval(sel['wiki'])} bits/byte. Wikipedia is a descriptive distribution shift. These project-visible published articles have different subject matter and vocabulary.")
    p(f"Across 64 middle/final contexts from the first 32 documents the winner agreed {di['top_matches']}/64 times. Exact teacher-to-student KL averaged {di['kl_bits']:.3f} bits: {di['root_kl_bits']:.3f} at the root and {di['conditional_kl_bits']:.3f} within tail groups. Mean total variation was {di['total_variation']:.3f}. The strict global tilt bound certified {di['certified']}/64 winners. Thirty-two identical beginning-of-story contexts are reported separately.")
    p("For positive normalized probabilities p and q, define e(i) = log q(i) − log p(i). A teacher's top-two log gap larger than max e − min e guarantees the same top symbol. The result follows by subtracting the two perturbed log scores. Normalization, a uniform neutral law and equal identity distances hold independently of whether this inequality holds in a trained model.")
    p("First fixed open generation, seed 23, temperature 0.8, top 40",sub)
    for k in (win,"reference"):
        v=obs["arms"][k]["samples"][0]
        p(f"<b>{label(k)}.</b> {sample(v['prompt']+v['text'],70)} <i>({v['stop']}, {len(v['ids'])} generated tokens)</i>",quote)
    flow.append(PageBreak())
    heading("Compressing MiniMind-3")
    p("We initialized a 6,142,208-parameter student from the 63,912,192-parameter full-SFT checkpoint. Eight original transformer layers keep their grouping of query and key/value heads. The tied vocabulary matrix uses rank 128, attention projections rank 64 and feed-forward projections rank 32. The student stores only the trained factors and normalization weights. A dense reconstruction of the initial factors in the original implementation verifies the independent inference path.")
    p(f"The recovery fit took {run['seconds']/60:.2f} minutes for 6,144 updates. Segments from Chinese and English public pretraining and instruction data alternate. The hard-target and teacher-distribution losses have equal weight; assistant positions alone contribute on instruction segments. Of {run['scheduled_positions']:,} scheduled positions, {sum(run['supervised_positions'].values()):,} supplied targets. The teacher may have seen the publisher's held material. Student training excludes exact protected text.")
    rows=[]
    for lang in ("zh","en"):
        for k in ("teacher","initial","final"):
            z=b["models"][k][lang]
            rows.append([lang.upper(),k,f"{z['bpb']:.4f}",interval(z["likelihood"]),f"{z['exact_pairs']}/32",f"{z['prefix_pairs']}/32"])
    table(["Lang.","Model","BPB","Excess BPB [95% CI]","Exact pairs","Prefix pairs"],rows,[42,58,55,160,73,77])
    for lang in ("zh","en"):
        z=b["models"]["final"][lang]
        p(f"{lang.upper()} complete-answer pair difference: {interval(z['free'])}. The combined registered criterion {'passed' if z['pass_gate'] else 'failed'}. Answer-prefix scores show how allowing extra words changes the result.",small)
    p("First fixed English open request",sub)
    for k in ("teacher","final"):
        v=original[k]["samples"][2]
        p(f"<b>{k.capitalize()}.</b> {sample(v['text'],70)} <i>({v['stop']})</i>",quote)
    flow.append(PageBreak())
    heading("Reading the same passage in two languages")
    external=read(s+"external.json")["models"]
    p("Belebele provides parallel, human-constructed reading questions in English and Simplified Chinese. We hash-ranked article addresses and retained one shared question from each of 128 passages. All four options were rotated through all four positions. Each item therefore has exactly one correct placement per letter. The supplied-choice score conditions the first-token distribution on A–D. The free score reads the first standalone letter from up to eight greedy tokens on the original ordering.")
    rows=[]
    for arm,desc in [("reference","Story reference"),("micro","EquiSymbol Micro"),("teacher","MiniMind-3"),("initial","Initial factors"),("final","Recovered factors")]:
        for lang in ("en","zh"):
            z=external[arm][lang]
            rows.append([desc,lang.upper(),f"{z['rotated_accuracy']:.1%}",f"{z['all_four']}/128",f"{z['free']}/128",str(z['cropped'])])
    table(["Model","Language","Rotation mean","All four","Free original","Cropped"],rows,[124,62,79,66,81,53])
    p("A constant preference for one letter scores 25% across rotations and passes zero complete rotations. Accuracy above that point can reflect the interpretation of the question, option content, or positional effects. The test does not isolate passage use. The story and dialogue families use different tokenizers, prompt formats and context limits; compare each compressed model to its own reference.")
    for arm,desc in [("micro","EquiSymbol Micro"),("final","Recovered MiniMind")]:
        en,zh=[external[arm][l] for l in ("en","zh")]
        p(f"{desc} change from its own reference in mean rotation accuracy: English {interval(en)}, Chinese {interval(zh)}. Intervals are over matched passages.",small)
    p("Bandarkar et al., The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants (ACL 2024). Source revision c8e56b6f. The identifier and all rotated predictions for each passage are in evidence/tenfold/external-rows.json. The study did not adapt any model using this benchmark.",small)
    flow.append(PageBreak())
    heading("Reading two-object records after matched adaptation")
    rec=read("evidence/tenfold-ledger/result.json")
    p("The original story models each scored zero of 48 on free counterfactual recall. We registered a separate intervention using the two final story checkpoints. Four of every five updates trained on English records about colors, locations and recipients. The fifth rehearsed stories. Each model received the same 8,192 updates of 32 examples. All parameters were trainable. Each checkpoint generates freely over all 8,192 tokens.")
    p("A family holds a pair of names and a pair of objects. We excluded the 128 evaluation families from adaptation. Each of the three tasks uses one familiar form and a fourth, previously unused wording per task. A pair earns credit only for two correct free answers, each followed by the model's end symbol. The two examples exchange the relevant values while asking the same question.")
    rows=[]
    for level,v in rec["levels"].items():
        for task in ("color","location","recipient"):
            rows.append([level,task,f"{v['counts']['small'][task]}/128",f"{v['counts']['large'][task]}/128"])
    table(["Wording","Question","1.03M reader","10.54M reader"],rows,[130,106,115,112])
    for level,v in rec["levels"].items():
        total=[sum(v["counts"][name].values()) for name in ("small","large")]
        p(f"{level.title()} wording: {total[0]}/384 small and {total[1]}/384 large. The 95% interval for the paired difference was [{100*v['ci'][0]:+.2f}, {100*v['ci'][1]:+.2f}] percentage points. The registered test {'passed' if v['passed'] else 'failed'}.")
    p("The prespecified requirements were at least 90% pairs correct overall for each model, at least 85% per task for the student and a lower interval of at least -5 percentage points. Intervals resample families. The corpus is procedural; vocabulary, number of entities and possible questions are limited.")
    source=read("evidence/tenfold-ledger/pairs.json")
    answers=read("evidence/tenfold-ledger/small-answers.json")
    good=next(i for i,row in enumerate(source) if row["small"] and row["large"])
    bad=next(i for i,row in enumerate(source) if not row["small"] and row["large"])
    for i,k in [(good,"First joint success"),(bad,"First loss against the large reader")]:
        x=source[i]
        first=x["records"][0][0].replace("\nQuestion: "," ").removesuffix("\nAnswer:")
        p(f"<b>{k}.</b> {escape(first)} After swapping the values, the expected answer changes from {x['records'][0][1]} to {x['records'][1][1]}. Micro emitted {answers[2*i]['text'].strip()} and {answers[2*i+1]['text'].strip()}.",small)
    st=rec['fresh_story_bpb']
    p(f"On 256 further unused stories the small model moved from {st['small_before']:.4f} to {st['small_after']:.4f} bits/byte, and the large one from {st['large_before']:.4f} to {st['large_after']:.4f}. These measurements quantify the effect of task adaptation on continuation.")
    flow.append(PageBreak())
    heading("Deployment, interpretation and reproduction")
    rows=[]
    for k,n in [("micro","EquiSymbol Micro"),("reference","Story reference"),("factored","Recovered MiniMind"),("teacher","MiniMind-3")]:
        t=cpu[k];rows.append([n,f"{t['parameters']:,}",f"{t['restore_seconds']:.3f}",f"{t['warm_tokens_per_second']:.1f}",f"{t['peak_rss_bytes']/2**20:.0f}"])
    table(["CPU checkpoint","Parameters","Restore, s","Tokens/s","Peak MiB"],rows,[142,87,78,75,83])
    p("Fresh processes, one CPU thread and identical prompt text. Throughput is 32 full-prefix greedy steps per pass, five warm repetitions, including positions after an end token to hold work fixed. Tokenizers differ between studies. Restore excludes module imports. Peak process RSS includes libraries. The browser verifies the vocabulary and weight digests before producing its first word.")
    p("A parameter count describes how much learned state is stored. Shared depth still consumes compute at every application. A direct finite identity code can make symbols equally distant and equiprobable at the neutral setting. Contextual probabilities, knowledge, ability to follow an instruction and quality of a long response remain empirical properties.")
    p("Scope",sub)
    p("Three initializations estimate first-stage seed sensitivity for the story model. Only one seed received each continuation and trained the matched factorized-flat comparator. The dialogue compression uses one teacher, rank allocation, recovery budget and training seed. Its teacher may have used the publisher's evaluation text. Bootstrap intervals quantify variation over the measured examples. Independent corpora, broader tasks and ratings by independent human readers would be needed for claims about general usefulness.")
    p("Reproducibility and related work",sub)
    p("EquiSymbol repository: github.com/lachlanchen/EquiSymbol. The research/tenfold directory contains the prospective protocols and runnable sources. evidence/tenfold and evidence/tenfold-dialogue contain full measurements, generated answers, trained-state hashes and fit logs. The public playground and CPU commands restore the released weights. The Lean 4.19 file research/formal/TenfoldTilt.lean checks three finite perturbation lemmas.",small)
    p("Dehghani et al., Universal Transformers (ICLR 2019, arXiv:1807.03819). Lan et al., ALBERT (ICLR 2020, arXiv:1909.11942). Grave et al., Efficient softmax approximation for GPUs (ICML 2017, arXiv:1609.04309). Hinton et al., Distilling the Knowledge in a Neural Network (2015, arXiv:1503.02531). Eldan and Li, TinyStories (2023, arXiv:2305.07759). MiniMind-3 official code 858008eb, published weights edba70ec, data 312afb4f. The controls evaluate parameter sharing, factorization and distillation as established techniques.",small)
    def footer(c,doc):
        c.setFillColor(colors.HexColor(gray));c.setFont("Helvetica",8);c.drawString(53,33,"EquiSymbol   /   Tenfold parameter study");c.drawRightString(A4[0]-52,33,str(doc.page))
    doc=SimpleDocTemplate(str(ROOT/"paper/tenfold.pdf"),pagesize=A4,leftMargin=56,rightMargin=56,topMargin=47,bottomMargin=49,
                          title="What survives a tenfold parameter reduction?",author="EquiSymbol")
    doc.build(flow,onFirstPage=footer,onLaterPages=footer)


if __name__=="__main__":
    main()
