"""Rebuild both articles from the completed single-GPU comparison and original pixels."""
import hashlib
import json
import os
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


def bridge_measurements():
    root = REPO / "evidence/vision-bridge-v1"
    fit = load(root / "fit.json")
    scores = load(root / "result.json")
    ink = load(root / "ink.json")
    columns = []
    for task, label in (("math", "Numeric table (/96)"), ("reading", "Pictured span (/32)"),
                        ("bus", "Both timetable turns (/31)")):
        values = [scores["arms"][a]["correct"][task] for a in ("stock", "previous", "bridge")]
        columns.append(label + " & " + " & ".join(map(str, values)) + r" \\")
    decision = "passed" if scores["qualified"] else "missed"
    ci = scores["comparisons"]["math"]["stock"]["ci95"]
    table = [r"\begin{center}\small\begin{tabular}{lrrr}\toprule",
             r"Correct responses & Stock & Previous & Image connection \\ \midrule",
             *columns, r"\bottomrule\end{tabular}\end{center}"]
    text = (f"The update {decision} the registered joint release criterion. Its paired numerical difference "
            f"against stock had a 95\\% interval of {ci[0]*100:+.1f} to {ci[1]*100:+.1f} percentage points. "
            f"The training loop used {fit['target_tokens']:,} target tokens in {fit['loop_seconds']:.1f} seconds. "
            f"At fixed hidden states on {ink['visible']} visible generated token positions, the mean foreground "
            f"overlap per passage was {ink['mean']['initial']:.3f} with the starting motor and "
            f"{ink['mean']['trained']:.3f} after training. This measures agreement with the token atlas.")
    second = load(REPO / "evidence/vision-bridge-midpoint-v1/result.json")
    more = [r"\begin{center}\small\begin{tabular}{lrrrr}\toprule",
            r"Further sources & Stock & Previous & Full & Half \\ \midrule"]
    for task, label in (("math", "Numeric table"), ("reading", "Pictured span"), ("bus", "Both timetable turns")):
        counts = [second["arms"][a]["correct"][task] for a in ("stock","previous","bridge","midpoint")]
        more.append(f"{label} (/{second['counts'][task]}) & " + " & ".join(map(str, counts)) + r" \\")
    more.append(r"\bottomrule\end{tabular}\end{center}")
    margin = second["comparisons"]["math"]["stock"]["ci95"]
    interpolation = ("A subsequent registered comparison multiplied only the four visual residual outputs by "
                     "one half. The coefficient was identical for every source. The next source-disjoint set of "
                     "questions used new pictured passages, tables and trips from the same underlying collections. "
                     "The midpoint " + ("passed" if second["qualified"] else "missed") +
                     " the specified accuracy and retention criteria. Its numerical difference from stock had a "
                     f"95\\% interval of {margin[0]*100:+.1f} to {margin[1]*100:+.1f} percentage points.")
    adaptive = load(REPO / "evidence/learned-visual-strength-v1/result.json")
    gate_fit = load(REPO / "evidence/learned-visual-strength-v1/fit.json")
    audit = load(REPO / "evidence/learned-visual-strength-v1/audit.json")
    if audit["result"] != sha(REPO / "evidence/learned-visual-strength-v1/result.json"):
        raise ValueError("Unverified visual strength results")
    third = [r"\begin{center}\small\begin{tabular}{lrrrrr}\toprule",
             r"New sources & Stock & Previous & Full & Half & Learned \\ \midrule"]
    for task, label in (("math","Numeric table"),("reading","CMRC span"),("bus","Both timetable turns"),
                        ("xquad","Additional XQuAD span")):
        counts = [adaptive["correct"][a][task] for a in ("stock","previous","bridge","midpoint","adaptive")]
        third.append(f"{label} (/{adaptive['counts'][task]}) & " + " & ".join(map(str,counts)) + r" \\")
    third.append(r"\bottomrule\end{tabular}\end{center}")
    gate_text = (f"Among 192 further training images, full strength alone answered {gate_fit['full_wins']} "
                 f"correctly and half strength alone answered {gate_fit['half_wins']} correctly. Only those "
                 "disagreements trained a balanced logistic classifier of image intensity profiles and spatial "
                 "ink density. The classifier chooses a single strength for each request. We evaluated it on "
                 "additional images with the same document formats, retaining a single decoder. All "
                 f"{audit['matched_native_episodes']} one- or two-turn episodes matched the selected fixed strength, "
                 "including token IDs and stopping. The classifier "
                 + ("met" if adaptive["qualified"] else "missed") +
                 " the five specified paired accuracy and retention criteria. The 64 CMRC passages came from "
                 "the public development set. Routes were excluded from training, and all held trips were new; "
                 "the question pattern and document design recurred across splits.")
    (PAPER / "strength-abstract.tex").write_text(
        f"A decision learned from pictured training documents gave {adaptive['correct']['adaptive']['math']}"
        f"/{adaptive['counts']['math']} correct numerical answers and completed both turns on "
        f"{adaptive['correct']['adaptive']['bus']}/{adaptive['counts']['bus']} timetables. "
        f"The unmodified backbone scored {adaptive['correct']['stock']['math']} and "
        f"{adaptive['correct']['stock']['bus']} on those tasks.\n")
    (PAPER / "bridge-measurements.tex").write_text("\n".join(table) + "\n" + text + "\n\n"
                                                + interpolation + "\n" + "\n".join(more) + "\n\n"
                                                + gate_text + "\n" + "\n".join(third) + "\n")


def character_measurements():
    root = REPO / "evidence/character-chat-v2"
    result, audit = load(root/"result.json"), load(root/"audit.json")
    if audit["result"] != sha(root/"result.json"):
        raise ValueError("Character recount differs from the evaluated system")
    fit = load(root/"fit.json")
    a = result["totals"]["fresh"]["candidate"]
    b = result["totals"]["fresh"]["incumbent"]
    lo, hi = [100 * z for z in result["paired"]["interval"]]
    clear = audit["explicit_missing"]["fresh"]["candidate"]
    paragraph = (
        "Two learned decisions use the page layout and question to select historical reading weights on one shared decoder. "
        "An initial character-fragment classifier intercepted an unrelated English translation request on all 66 dictionary images. "
        f"Its replacement used separate English words and Chinese character fragments, {fit['positive']} formation questions "
        f"and {fit['negative']:,} ordinary training requests. The generative weights were held fixed. "
        "The independent test comprised 32 further headword families from the same edition, each shown with its explanation present and removed. "
        "A paired success required both directional component roles, all listed script categories and natural stopping on the full page, "
        "plus an acknowledgement of insufficient evidence without an asserted decomposition on the stripped page. "
        f"Successes rose from {b['both']}/32 to {a['both']}/32 (paired family-bootstrap 95\\% interval "
        f"for the increase {lo:.1f} to {hi:.1f} percentage points). The new model gave {a['full']}/32 complete full-page answers. "
        f"On stripped pages {a['missing']}/32 met the registered abstention rule, of which {clear} explicitly named the missing evidence or analysis. "
        f"All {audit['distractor_checks']:,} unrelated-question checks on dictionary pictures kept the ordinary document reader. "
        "Seven singleton controls, including both turns of a timetable conversation, reproduced the earlier tokens, stopping decisions and predicted pixels. "
        "The dictionary targets use conventional phrasings. These measurements cover reading one edition on a familiar layout. "
        "Historical dating and cross-edition interpretation remain unmeasured."
    )
    practice = REPO/"evidence/character-reader-practice"
    update, fitted, witness = [load(practice/name) for name in ("result.json","fit.json","audit.json")]
    if witness["result"] != sha(practice/"result.json"):
        raise ValueError("Unverified paired practice results")
    a, b = [update["totals"]["fresh"][key] for key in ("updated","released")]
    low, high = [v*100 for v in update["paired"]["interval"]]
    paragraph += (
        f"\n\nWe then updated the {fitted['trainable']:,} character parameters on 768 additional headword families, "
        "pairing each complete page with a version lacking its source explanation. Half of the training families showed multiple script categories. "
        f"One card carried out {fitted['updates']} updates on {fitted['supervised_tokens']:,} supervised tokens. "
        f"On a further 48 reserved families, complete full-page answers changed from {b['full']} to {a['full']}, "
        f"missing-page acknowledgements from {b['missing']} to {a['missing']}, and paired successes from {b['both']} to {a['both']}. "
        f"The paired 95\\% interval for the change was {low:.1f} to {high:.1f} percentage points. "
        + ("The updated weights passed the prospective release criteria." if update["qualified"] else
           "The update missed the prospective release criteria, so the previous weights remained in service."))
    (PAPER/"character-measurements.tex").write_text(paragraph+"\n")


def build():
    from native_figure import build as native_figure
    native_figure()
    from native_terminal import build as native_terminal_section
    native_terminal_evidence = native_terminal_section(REPO)
    from native_grounded import build as grounded_section
    grounded_evidence = None
    if (REPO/"evidence/native-grounded-v1/decision.json").is_file():
        grounded_evidence = grounded_section(REPO, PAPER)
    elif (PAPER/"native-grounded.tex").exists():
        raise ValueError("Generated passage-reading section has no terminal decision")
    character_measurements()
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
    delta=contrasts["macro_bits"]
    macros.extend([r"\newcommand{\matchedloss}{"+f"{delta[0]:+.3f}"+r"}",
                   r"\newcommand{\qualitydecision}{"+("met" if tied else "missed")+r"}"])
    (PAPER/"measurements.tex").write_text("\n".join(macros)+"\n")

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
        txt[-1]+=f" The GPU board meter recorded {result['training_board_kwh']:.3f} and {conventional['training_board_kwh']:.3f} kWh over the corresponding optimization intervals."
    txt.append("The original development rule "+("accepted this optical update for serving." if result["decision"]["accepted"] else "retained the preceding serving checkpoint."))
    book_candidates = [p for p in (PUBLIC/"rounds").glob("*/result.json")
                       if load(p)["bindings"]["parent"] == result["candidate"]]
    book = load(next(p for p in book_candidates
                     if p.parent.name == "7587d89bbd94bed4fa289785256a4ec1ecb702d42bfbd45c928c907059be3334"))
    book_source = load(PUBLIC/"book-sources.json")
    book_decision = book["decision"]
    book_effect = book_decision["bits_delta"]["new_material"]
    txt.append(f"A second delivery paired {book_source['seal_examples']:,} photographed headings from the 1873 Kyoto edition of the Shuowen with transcribed entries and sampled {book_source['wiki_examples']:,} WikiText-2 passages. Of the 2,048 examples, 28 were held for validation. The second fit completed {book['steps']:,} updates on {book['rows']:,} presentations including replay. Its new-material validation loss changed by {book_effect:+.3f} bits per token. The previously specified joint retention rule " + ("accepted the new weights." if book_decision["accepted"] else "retained the first optical checkpoint.") + r" Source images and articles were grouped before splitting~\cite{seal,wiki}.")
    average = load(PUBLIC/"average/result.json")
    def fresh_loss(label):
        d = load(PUBLIC/"average"/(label+"-fresh.json"))["domains"]
        return sum(r["bits"] for r in d.values()) / len(d)
    txt.append(f"On a second disjoint panel of 120 sources, macro reference loss was {fresh_loss('original'):.3f} bits per token for the original backbone, {fresh_loss('last'):.3f} after the final update, and {fresh_loss('average'):.3f} for the arithmetic mean of five late checkpoints. The averaged checkpoint " + ("passed" if average["qualified"] else "missed") + " the joint development and fresh-panel criteria.")
    transfer=load(PUBLIC/"transfer/result.json")["models"]
    transfer_table=[r"\begin{center}\small\begin{tabular}{lrrrrr}\toprule",
                    r"Checkpoint & English & Chinese & Heads & Entries & Wiki bits/token\\\midrule"]
    for key,label in (("original","Original"),("first_update","First optical"),("serving","Book update")):
        m=transfer[key]
        by=m["both_orders"]
        transfer_table.append(f"{label} & {by['eng_Latn']}/64 & {by['zho_Hans']}/64 & {m['seal_heads']}/32 & {m['seal_entries']}/32 & {m['wiki_mean_bits']:.3f}"+r"\\")
    txt.extend(["Each Belebele source was presented in both option orders. Both answers had to be correct. We also asked for a free headword and entry from each unseen printed seal, and scored continuations from 32 withheld Wikipedia articles.",
                "\n".join(transfer_table+[r"\bottomrule\end{tabular}\end{center}"])])
    reading = load(PUBLIC/"transfer/paired-reading.json")["results"]["serving"]["bilingual"]
    txt.append(f"Across both languages, requiring both option orders gave the book update a {100*reading['delta']:.1f} percentage-point advantage over the original checkpoint (exploratory 95\\% interval {100*reading['interval'][0]:.1f} to {100*reading['interval'][1]:.1f}, resampling the 64 bilingual sources together). In a free unit-conversion question the book model gave 100 metres per kilometre. The original checkpoint gave 1,000.")
    from research.vision_seal_examples import draw
    draw()
    txt.append(r"""\begin{figure}[ht]\centering
\includegraphics[width=\linewidth]{held-seals.png}
\caption{The first incorrect and first correct headwords in the 32-source held roster. The model read each original printed seal in isolation and generated its entry. On the second crop it identified the headword and reproduced the final component formula, while changing the opening definition. The upper and lower text on each row show the edition and the generated response. Images from the Kyoto collection, CODH Seal Character Dataset, CC BY-SA 4.0~\cite{seal}.}
\end{figure}""")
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
    batch_path=PUBLIC/"batched/preflight.json"
    if batch_path.exists():
        probe=load(batch_path)
        txt.append(f"Within the original four-example optimizer groups, we right-padded independent histories, gathered the supervised answer states and projected them together. On the first eight training groups at the fitted optical checkpoint, serial divided by batched elapsed time was {probe['serial_over_batched']:.2f}. The minimum cosine between full trainable gradient vectors was {min(r['cosine'] for r in probe['rows']):.5f}. The preflight " + ("qualified for a full matched pass." if probe["passed"] else "missed the prespecified threshold for a full matched pass."))
    batch_full=PUBLIC/"batched/result.json"
    if batch_full.exists():
        run=load(batch_full)
        r=run["comparisons"]["optical_serial"]
        c=run["comparisons"]["attention_only"]
        txt.append(f"The batched optical fit processed all {run['targets']:,} supervised tokens in {run['training_seconds']/60:.1f} minutes, a {r['serial_over_batched']:.2f}-fold speed ratio versus serial optical training. Relative to serial attention-only training the time ratio was {c['serial_over_batched']:.2f}. The batched fit " + ("met" if c["near_parity"] else "missed") + " the three registered quality margins against the attention-only comparator. Both architectures can use batching; these timings compare the measured implementations.")
    retention_path=PUBLIC/"retention/result.json"
    if retention_path.exists():
        study=load(retention_path)
        models=study["models"]
        txt.append("We halved the residual scales of the book update and retained its trained pixel motor. In the independent test split, the number of conversion items answered numerically in both languages was "
                   + ", ".join(str(models[k]["test"]["numeric_both"]) for k in ("original","book","half"))
                   + " out of 16 for the original, book and half-strength models, respectively. On short free answers across 24 held bilingual XQuAD articles~\\cite{xquad}, their mean span F1 values were "
                   + ", ".join(f"{models[k]['test']['xquad_f1']:.3f}" for k in ("original","book","half"))
                   + ". The fixed rule "+("accepted the half-strength checkpoint." if study["promoted"] else "retained the book checkpoint."))
    paired_path=PUBLIC/"retention/paired-articles.json"
    if paired_path.exists():
        rr=load(paired_path)["comparisons"]["test"]
        lo,hi=rr["paired_interval"]
        relaxed=rr["last_number_both"]
        txt.append(f"Resampling the 24 bilingual test articles together gave an exploratory book-minus-original span F1 difference of {rr['f1_delta']:+.3f} (95\\% interval {lo:+.3f} to {hi:+.3f}). The numeric task required a bare number. Counting the last numeric literal even in a longer reply gave {relaxed['original']}/16 original and {relaxed['book']}/16 book answers correct in both languages.")
    attention_timing=PUBLIC/"batched/attention-timing.json"
    if attention_timing.exists():
        timing=load(attention_timing)
        txt.append(f"On the same eight training groups, conventional attention alone was {timing['conventional_serial_over_batched']:.2f} times faster with batching. With batching on both sides, the optical forward and backward steps took {timing['batched_optical_over_conventional']:.2f} times as long as conventional attention. This eight-group timing excludes optimizer steps.")
    storage_path=PUBLIC/"weight-storage/result.json"
    if storage_path.exists():
        store=load(storage_path)
        full,compact=[store["resources"][k] for k in ("original","int8")]
        x=store["contrasts"]["primary"]["printed_f2"]
        txt.append(f"Storing the book model's frozen text matrices as eight-bit rowwise codes reduced resident tensor bytes from {full['resident_bytes']/1e9:.2f} to {compact['resident_bytes']/1e9:.2f} GB. The allocated peak on eight real Adam updates fell from {full['training']['peak_allocated']/1e9:.2f} to {compact['training']['peak_allocated']/1e9:.2f} GB, with a time ratio of {store['training_time_ratio']:.2f}. Visual exact accuracy matched on both 48-question panels. The primary pictured translation difference was {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]. The second panel passed all three margins; the first missed the translation requirement.")
    book_path=PUBLIC/"reference-books/decision.json"
    if book_path.exists():
        further=load(book_path)
        before=further["metrics"]["parent"]; after=further["metrics"]["candidate"]
        p=before["formation"]; q=after["formation"]
        book_inputs=load(PUBLIC/"reference-books/preparation.json")["training_counts"]
        txt.append(r"\subsection*{Learning character formation from a reference book}")
        txt.append(f"A further update used {book_inputs['formation']} source-addressed descriptions of character formation from a supplied oracle-bone dictionary, {book_inputs['seal']:,} Kyoto heads and {book_inputs['cmrc']:,} Chinese reading articles. A separate 24-family test asked for an explanation with a different question wording. Mean reference loss moved from {p['bits']:.3f} to {q['bits']:.3f} bits per token and free-answer character F2 from {p['f2']:.3f} to {q['f2']:.3f}. Overlap measures the wording of the answer. Independently established historical accuracy would require expert review. The registered deployment rule "+("accepted" if further["accepted"] else "rejected")+r" this update. Source-family separation and question provenance are recorded in the data receipt~\cite{oraclebook,cmrc}.")
        table = [r"\begin{center}\small\begin{tabular}{lrr}\toprule",
                 r"Held task & Prior book update & Further update\\\midrule"]
        external = further["transfer"]
        for label, a, b in [
            ("XQuAD test span F1", f"{before['reading']['test']['xquad_f1']:.3f}",
             f"{after['reading']['test']['xquad_f1']:.3f}"),
            ("Test conversions correct in both languages", str(before["reading"]["test"]["numeric_both"])+"/16",
             str(after["reading"]["test"]["numeric_both"])+"/16"),
            ("English reading in both option orders", str(transfer["serving"]["both_orders"]["eng_Latn"])+"/64", str(external["belebele"]["eng_Latn"])+"/64"),
            ("Chinese reading in both option orders", str(transfer["serving"]["both_orders"]["zho_Hans"])+"/64", str(external["belebele"]["zho_Hans"])+"/64"),
            ("Correct photographed seal headings", str(transfer["serving"]["seal_heads"])+"/32", str(external["heads"])+"/32"),
            ("Complete photographed seal entries", str(transfer["serving"]["seal_entries"])+"/32", str(external["entries"])+"/32")]:
            table.append(f"{label} & {a} & {b}" + r"\\")
        txt.append("\n".join(table+[r"\bottomrule\end{tabular}\end{center}"]))
    meaning_path = PUBLIC / "reference-books/meaning.json"
    if meaning_path.exists():
        review = load(meaning_path)
        if review["source"] != sha(book_path):
            raise ValueError("Formation review does not match the reported predictions")
        counts = review["counts"]
        txt.append(f"One model reader familiar with the study design compared each anonymously presented reply with the corresponding book entry. The prior and further updates earned whole credit on {counts['parent'].get('whole',0)}/24 and {counts['candidate'].get('whole',0)}/24 explanations. There were {review['gains']} gains and {review['losses']} losses. The paired 95\\% family interval for the change in whole credit was {100*review['interval'][0]:+.1f} to {100*review['interval'][1]:+.1f} percentage points. These votes measure agreement with one edition. The study had no independent palaeographer.")
    pictured_path = PUBLIC / "reference-books/pictured/meaning.json"
    if pictured_path.exists():
        pic = load(pictured_path)
        votes = pic["counts"]
        txt.append(f"We then gave the book checkpoint re-typeset entry images from the same local EPUB. Each request asked for a brief supported explanation, with permission to acknowledge missing evidence. The corresponding entry earned {votes['page']['whole']}/24 whole answers and {votes['page']['partial']}/24 partials. A different entry and no image each earned zero whole answers. The model declined {votes['exchanged']['declined']}/24 exchanged entries. The correct page gained {pic['gains']} complete explanations and lost {pic['losses']} against the exchanged page (paired family interval {100*pic['interval'][0]:.1f} to {100*pic['interval'][1]:.1f} percentage points). One masked model reader graded all conditions. The experiment measures reading an explicit explanation. The early-glyph outlines encoded with the EPUB's unavailable substitution font were represented by squares.")
    exact_path=PUBLIC/"exact-storage/result.json"
    if exact_path.exists():
        cert=load(exact_path)
        a,b=[load(PUBLIC/"exact-storage"/(k+".json")) for k in ("bf16","exact")]
        txt.append(f"Packing the original BF16 exponent bits preserved all {cert['packing']['verified_weights']:,} frozen text weights. The exact and conventional storage paths "+"matched on the six generations and their supplied-reference scores. Optimizer states differed in the eight-update replay. "
                   + f"The training peak changed from {a['training']['peak']/1e9:.2f} to {b['training']['peak']/1e9:.2f} GB; the measured packed-to-original time ratio was {cert['seconds_ratio']:.2f}."+r" Earlier compression work also exploits the distribution of BF16 exponents~\cite{zipnn}.")
    native_path = PUBLIC / "native-storage/result.json"
    deterministic_path = PUBLIC / "deterministic-storage/result.json"
    if native_path.exists() and deterministic_path.exists():
        rep = load(deterministic_path)
        copies = [load(deterministic_path.parent / (r+".json")) for r in ("bf16", "native")]
        p0,p1 = [r["training"]["peak"]/1e9 for r in copies]
        txt.append(f"Two ordinary uncompressed runs also produced different optimizer states. With deterministic PyTorch operations, math attention and the native linear adjoint, the uncompressed repeats " + ("agreed" if rep["baseline_repeats"] else "differed") + f". Packed storage reproduced {sum(rep['steps_equal'])}/8 complete optimizer steps of its matched control. Allocated peaks were {p0:.2f} and {p1:.2f} GB for the conventional and packed runs, respectively, and packed training took {rep['seconds_ratio']:.2f} times as long. All six sets of free outputs and scores " + ("matched." if rep["free_and_score_parity"] else "differed between the two paths."))
    utility_path = PUBLIC / "page-utility/decision.json"
    if utility_path.exists():
        utility = load(utility_path)
        parent, fitted = (utility["articles"][arm] for arm in ("parent", "fitted"))
        low, high = utility["paired"]["joint"]["ci"]
        txt.append(r"\subsection*{Answering from the right page}")
        txt.append("We continued training the visual residual for 437 updates on 1,746 pictured and text presentations. "
                   "This improved detection of exchanged Chinese article pages, but on the first 32 new articles "
                   "exact matched-page answers fell from 19 to 16. Complete dictionary explanations fell from 11 to 7 of 24. "
                   "A 2,049-parameter logistic classifier could select either learned residual using the last hidden state "
                   "of the pictured question. On a second set of 32 articles it raised joint successes from 9 to 14, "
                   "while complete dictionary explanations fell to 6. We then trained the classifier to retain the earlier "
                   "residual on dictionary pages and calibrated the threshold on 496 requests before testing 32 further articles.")
        txt.append(f"For the same question, joint success required an exact answer with the matching page and an explicit "
                   f"acknowledgement of missing evidence with an unrelated page. One model reader graded exchanged-page replies "
                   f"with model identity masked. Joint successes changed from {parent['joint']} to {fitted['joint']} of 32 "
                   f"(paired 95\\% bootstrap interval for the difference {100*low:+.1f} to {100*high:+.1f} percentage points). "
                   f"Exact matched-page answers changed from {parent['exact']} to {fitted['exact']}. The final selector yielded "
                   f"{utility['book_counts'].get('whole', 0)}/24 complete explanations on the previous dictionary set. "
                   f"Across 16 additional dictionary families it reproduced {utility['additional_book_equal']} original responses, "
                   f"and it reproduced {utility['text_equal']}/160 text-only responses. The additional families had supplied training "
                   "material to the page residual and were held out of classifier fitting. Upstream pretraining exposure is unknown.")
    paired_reading = PUBLIC / "paired-reading/decision.json"
    if paired_reading.exists():
        paired_study = load(paired_reading)
        released, updated = (paired_study["counts"][k]["all"] for k in ("released","paired"))
        train = load(paired_reading.parent/"fit.json")
        txt.append(r"\subsection*{Two natural questions about the same page}")
        txt.append(f"Each of {train['families']:,} Chinese training passages supplied two authentic questions with "
                   f"distinct answer spans, evenly split between CMRC and DRCD~\\cite{{cmrc,drcd}}. The same image was "
                   f"shown with each unmodified question. A single graphics card trained the reading residual on "
                   f"{train['rows']:,} presentations in {train['seconds']/60:.1f} minutes. Both evidence classifiers "
                   "used one multimodal state to select the residual before free generation.")
        lo, hi = paired_study["paired"]["exact"]["ci"]
        txt.append(f"Across 64 further development articles, exact span matches changed from {released['exact']} "
                   f"to {updated['exact']} out of 128, a paired 95\\% interval of {100*lo:+.1f} to {100*hi:+.1f} percentage "
                   f"points for the difference. Both questions were exact on {released['both']} and {updated['both']} pages. "
                   f"On the first natural question per page, a single masked model reader credited {released['whole']} "
                   f"and {updated['whole']} complete facts, allowing longer answers and checking added details against the "
                   f"passage. Exchanged-page evidence refusals changed from {released['decline']} to {updated['decline']} "
                   f"out of 64. The registered release criteria were " + ("met." if paired_study["accepted"] else "missed.") +
                   " Both tests used re-typeset pages of published texts. Upstream exposure is unknown.")
        layouts = [load(paired_reading.parent / (arm + "-layout.json"))["counts"]
                   for arm in ("released", "paired")]
        middle = paired_study["paired"]["whole"]["ci"]
        txt.append(f"The paired interval for the change in complete meaning was {100*middle[0]:+.1f} to "
                   f"{100*middle[1]:+.1f} percentage points. On a separately specified subset of 32 first "
                   f"questions with a second typeface and line width, exact matches increased from "
                   f"{layouts[0]['serif']['exact']} to {layouts[1]['serif']['exact']}. With the image omitted "
                   f"the previous system gave {layouts[0]['no_page']['exact']} exact answers on those questions. "
                   f"The updated system reproduced {paired_study['books_identical']} of 24 earlier book replies "
                   f"token for token and answered {paired_study['chart_science']} of 48 chart and science questions correctly.")
    history = PUBLIC / "historical-glyph"
    if (history / "dual-review.json").is_file():
        if sha(PAPER / "historical-mountain.png") != load(history / "public-browser.json")["manuscript_grid"]:
            raise ValueError("Historical specimen figure differs from the public browser capture")
        txt.append(r"\input{historical-glyph}")
    formation = history / "formation-views"
    if (formation / "view-control.json").is_file():
        decision = load(formation / "results.json")
        controls = load(formation / "view-control.json")["contrasts"]
        fit = load(formation / "fit.json")
        audit = load(formation / "source-audit.json")
        tested = decision["n"]
        arms = decision["totals"]
        candidate = arms["candidate"]
        joint = controls["full_joint"]
        bounds = [100*x for x in joint["interval"]]
        txt.append(r"\paragraph{Two views of a character entry.} "
            + rf"We adapted the bilingual reader on {audit['train_records']:,} pictured requests across {audit['train_families']:,} head families in {fit['seconds']:.0f} seconds on two RTX 4090 D devices. "
            + r"The generative objective supervises the same answer from two views preserving the cited entry, an application of positive-view selection studied for representation alignment~\cite{platonic}. "
            + f"The second view changed the input pixels on {audit['distinct_second_views']} of 1,090 pairs. An equal-update control repeated the complete page. "
            + f"On {tested} held heads, direction of both components or the edition's depiction together with all listed categories scored {candidate['full']['joint']} for the paired views, {joint['repeat']} for repeated pages, {arms['bilingual']['full']['joint']} for the previous bilingual reader and {arms['general']['full']['joint']} for the general reader. "
            + f"The paired-view difference from repetition had a 95\% head-bootstrap interval of [{bounds[0]:.1f}, {bounds[1]:.1f}] percentage points. "
            + f"Exchanging entire pages gave {candidate['exchanged']['joint']}/{tested} against the original recipients. Removing the written evidence elicited an explicit uncertainty response on {candidate['missing']['abstains']}/{tested}. "
            + f"On the original 24 bilingual requests the adapted reader recovered {decision['retention']['joint']} complete Chinese--English pairs. "
            + f"All {tested} families were held out of this continuation, although {audit['inherited_kyoto_training_heads']} heads occurred in an earlier Kyoto training roster. "
            + "The scoring rule accepts explicit role bindings and edition wording. Historical accuracy outside these entries and general conversation require separate evaluation.")
    transfer = history / "natural-formation"
    if (transfer / "results.json").exists():
        reading = load(transfer / "results.json")
        fresh = reading["n"]
        new = reading["arms"]["natural"]
        parent_answers = reading["arms"]["parent"]
        ci = [100*x for x in reading["interval"]]
        txt.append(r"\paragraph{Transfer to new questions.} "
            + f"A further continuation used the same images and target answers with 12 alternative training questions. On {fresh} additional compound heads, four unseen question wordings elicited both fields on {new['full']['joint']} pages versus {parent_answers['full']['joint']} for the preceding model. "
            + f"There were {reading['wins']} paired gains and {reading['losses']} losses (95\% interval [{ci[0]:.1f}, {ci[1]:.1f}] percentage points). "
            + f"On stripped pages {new['missing']['abstains']}/{fresh} acknowledged missing evidence. On the earlier 44-page question it gave {new['canonical']['joint']} joint answers. "
            + f"The continuation retained {new['bilingual']['joint']}/24 complete bilingual pairs. No further depictions were available under the family exclusions. The comparison combines additional optimization with training-question diversity.")
    bridge_measurements()
    example(directory,pf)
    (PAPER/"resultparagraph.tex").write_text("\n\n".join(txt)+"\n")
    scratch=REPO/".local/multimodal/paper-build"
    scratch.mkdir(parents=True,exist_ok=True)
    for name in ("nature","neurips"):
        cmd=["pdflatex","-halt-on-error","-interaction=nonstopmode",f"-output-directory={scratch}",name+".tex"]
        for _ in range(2):
            with (scratch/(name+"-stdout.txt")).open("w") as log:
                subprocess.run(cmd,cwd=PAPER,stdout=log,stderr=subprocess.STDOUT,check=True,
                               env={**os.environ,"SOURCE_DATE_EPOCH":"1796947200","FORCE_SOURCE_DATE":"1","TZ":"UTC"})
        log=(scratch/(name+".log")).read_text(errors="replace")
        if "undefined references" in log or "undefined citations" in log:
            raise RuntimeError("Unresolved manuscript reference")
        shutil.copyfile(scratch/(name+".pdf"),PAPER/(name+".pdf"))
    evidence=dict(round_one=sha(directory/"result.json"),attention_control=sha(control_path/"result.json"),
                  transfer=sha(PUBLIC/"transfer/result.json"),late_average=sha(PUBLIC/"average/result.json"),book_round=book["candidate"],optical_minus_attention=contrasts,near_parity=parity,all_near_parity=tied,
                  files={f:sha(PAPER/f) for f in ("nature.pdf","neurips.pdf","next-token-ink.png","held-seals.png","native-development.pdf","native-values.tex")})
    for name,path in (("readout",cluster),("batched_preflight",batch_path),("batched_fit",batch_full),("retention",retention_path),("reading_pairs",paired_path),("conventional_batching",attention_timing),("int8",storage_path),("reference_books",book_path),("formation_review",meaning_path),("pictured_review",pictured_path),("lossless",exact_path),("native",native_path),("deterministic",deterministic_path)):
        if path.exists():
            evidence[name]=sha(path)
    for cohort in ("grounded-pages", "page-evidence", "page-utility", "paired-reading"):
        decision = PUBLIC / cohort / "decision.json"
        if decision.exists():
            evidence[cohort] = sha(decision)
    if (history / "dual-review.json").is_file():
        evidence["historical_glyph"] = {name:sha(history / name) for name in
            ("evaluation.json", "compact-fit.json", "public-browser.json", "reading-review.json", "dual-review.json")}
        if (history / "bilingual/result.json").is_file():
            evidence["historical_glyph"]["bilingual/result.json"] = sha(history / "bilingual/result.json")
    if (formation/"view-control.json").is_file():
        evidence["formation_views"] = {f:sha(formation/f) for f in ("fit.json","repeat-fit.json","source-audit.json","results.json","view-control.json")}
    if (transfer / "results.json").exists():
        evidence["formation_question_transfer"] = {f:sha(transfer/f) for f in ("reservation.json","fit.json","results.json")}
    external = REPO / "evidence"
    reports = (
        "public-qa-v1/freeze.json", "public-qa-v1/scores.json", "public-qa-v1/arc-content.json",
        "dialogue-stage-v1/training.json", "dialogue-stage-v1/likelihood.json", "dialogue-stage-v1/ifeval-grades.json",
        "table-reasoning-v1/fit.json", "table-reasoning-v1/scores.json", "table-reasoning-v1/source-recount.json",
        "table-reasoning-v1/long-answers.json", "table-reasoning-v1/general-retention.json",
        "visual-residual-v1/freeze.json", "visual-residual-v1/result.json",
        "visual-residual-v1/desk/result.json", "visual-residual-v1/desk/conversation.png",
        "vision-bridge-v1/data.json", "vision-bridge-v1/fit.json", "vision-bridge-v1/result.json",
        "vision-bridge-v1/freeze.json", "vision-bridge-v1/ink.json", "vision-bridge-v1/audit.json",
        "vision-bridge-v1/merger-norms.json", "vision-bridge-midpoint-v1/result.json",
        "vision-bridge-midpoint-v1/freeze.json", "vision-bridge-midpoint-v1/audit.json",
        "learned-visual-strength-v1/fit.json", "learned-visual-strength-v1/result.json",
        "learned-visual-strength-v1/held-freeze.json", "learned-visual-strength-v1/audit.json",
        "learned-visual-strength-v1/desk/result.json", "learned-visual-strength-v1/desk/arithmetic.json",
        "learned-visual-strength-v1/character/result.json",
        "character-chat-v1/result.json", "character-chat-v2/result.json", "character-chat-v2/audit.json",
        "character-chat-v2/desk/replay.json", "character-reader-practice/result.json",
        "character-reader-practice/fit.json", "character-reader-practice/audit.json", "character-reader-practice/desk/gain/replay.json",
    )
    if native_terminal_evidence:
        evidence["independent_native_release"] = native_terminal_evidence
        evidence["files"]["native-terminal.tex"] = sha(PAPER/"native-terminal.tex")
    if grounded_evidence:
        evidence["native_grounded"] = grounded_evidence
        evidence["files"]["native-grounded.tex"] = sha(PAPER/"native-grounded.tex")
    evidence["external_general_questions"] = {name: sha(external / name) for name in reports}
    (PAPER/"evidence.json").write_text(json.dumps(evidence,indent=2)+"\n")


if __name__=="__main__":
    build()
