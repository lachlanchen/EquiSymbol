"""Train request selection and reserve held character families for a separate replay."""
import base64
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from sklearn.linear_model import LogisticRegression

from radial.character_chat import fragments
from radial.visual_strength import layout, perturbed
from research.formation_prompt_transfer import PRIVATE, RESULT, TRAIN_Q
from research.formation_views import DATA, FAMILY, LABELS, edition, rank, store
from research.historical_bilingual import FOLDER
from research.public_qa_data import sha,write
from research.table_reasoning import pictured
from research.vision_bridge_data import read
from research.vision_paths import ilm_root
from research.visual_strength_data import sources

OUT=Path("evidence/character-chat-v1")
CHOICE=Path("models/vision-chat/controls/character-request.json")
LOCAL=Path(".local/public-qa-v1/character-chat")
TEST_QUESTIONS=(
    "我对图中这个字的来历很好奇。哪些部件分别提示字义和读音？页上有哪些古文字类别？没有依据请说清楚。",
    "帮我读读这页古文字资料：作者怎样分析构形，列举了哪些书体？",
    "According to this page, which part gives the meaning, which gives the sound, and which script forms appear? Answer in Chinese.",
    "按图中的说法，这个字为什么写成这样？请把形旁、声旁和出现的书体告诉我。")
DISTRACTIONS=("Please translate 'It will rain tomorrow' into Chinese.",
              "帮我把“明天见”译成英语。","Calculate seventeen plus twenty-three.",
              "请用一句话介绍你的用途。")
POSITIVE=("这个汉字的演变历史是什么？请依据图中展示的字形说明。","请按字书讲讲这个字的来历。",
          "这个字的形旁和声旁各是什么？","这张资料上的古文字有哪些写法？",
          "How did this character evolve? Explain its origin from the printed entry.",
          "What do the semantic and phonetic components mean here? Which scripts are shown?",
          "Describe the construction of the Chinese character in the picture and its historical forms.",
          "Show me how this Chinese character got its shape.","How is the headword analysed in this dictionary entry?")
NEGATIVE=("把本页的英语译成中文。","这个字怎么读？","请翻译这句话。","What is the English gloss?",
          "Can you summarize this passage?","请描述页面背景的颜色。","明天去哪里吃饭？","Tell me a joke.",
          "Translate the following line to English.","What are the opening hours?","Write a short poem.",
          "请数出图片里有多少行。","Please add the numbers in the table.","请用中文说说天气。")


def read_image(row):
    path=Path(row["path"])
    if len(path.stem)==64 and sha(path)!=path.stem:
        raise ValueError("Changed training image")
    with Image.open(path) as im:
        return im.convert("RGB")


def fit():
    rows=read(PRIVATE/"train.json")
    assert sha(PRIVATE/"train.json")==read(RESULT/"reservation.json")["train"]
    doc=sources("calibration")
    pos=sorted((r for r in rows if r["source"].startswith("desk-")),key=lambda r:rank("gate/"+r["path"]))[:384]
    docrows=[r for group in doc.values() for r in group]
    negative=sorted({r["prompt"] for r in rows if not r["source"].startswith("desk-")}
                 | {q for r in docrows for q in r.get("questions",[r.get("question","")])} | set(NEGATIVE))
    positive=sorted(set(TRAIN_Q)|set(POSITIVE))
    assert not set(positive+negative)&set(TEST_QUESTIONS+DISTRACTIONS)
    def logistic(x,y):
        est=LogisticRegression(C=1,class_weight="balanced",solver="liblinear",random_state=612120).fit(x,y)
        return dict(weights=est.coef_[0].tolist(),bias=float(est.intercept_[0]))
    pixels=[];labels=[]
    for group,reader,value in ((pos,read_image,1),(docrows,lambda r:pictured(r["page"]),0)):
        for r in group:
            im=reader(r)
            pixels.extend((layout(im),layout(perturbed(im))))
            labels.extend([value,value])
    state=dict(layout=logistic(pixels,labels), intent=logistic([fragments(t) for t in positive+negative],
                     [1]*len(positive)+[0]*len(negative)))
    write(CHOICE,state)
    write(OUT/"fit.json",dict(choice=sha(CHOICE),positive_pages=len(pos),negative_pages=len(docrows),
        positive_questions=len(positive),negative_questions=len(negative),train=sha(PRIVATE/"train.json"),
        calibration=sha(Path(".local/public-qa-v1/learned-strength/calibration.json")),
        images=[Path(r["path"]).stem for r in pos],parameters=sum(len(v["weights"])+1 for v in state.values()),
        specialist=read(RESULT/"fit.json")["weights"],bridge=sha(CHOICE.with_name("vision-bridge.safetensors")),
        strength=sha(CHOICE.with_name("learned-visual-strength.json")),protocol=sha(OUT/"protocol.md")))


def dictionary_pool(prior):
    old=read(PRIVATE/"test.json")+read(DATA/"test.json")
    blocked={FAMILY(r["head"]) for r in read(PRIVATE/"train.json")+old+read(FOLDER/"rows.json")}
    blocked.update(FAMILY(r["head"]) for r in prior)
    # Keep the concurrently trained model's own diagnostic and adaptation families separate.
    dated=Path(".local/multimodal/long-vision-v1/edition-clauses")
    for f in ("development.json","train.json"):
        blocked.update(FAMILY(r["head"]) for r in read(dated/f))
    desk={k:v for f in sorted(Path("docs/glyphs/sources").glob("*.json")) for k,v in read(f).items()}
    pool={}
    with gzip.open(ilm_root()/"datasets/ilm_etym/zh/shuowen.jsonl.gz","rt") as lines:
        for line in lines:
            entry=json.loads(line);head=entry["char"];d=desk.get(head);g=FAMILY(head);analysis=edition(entry)
            if (g in blocked or not analysis or analysis["kind"]!="compound" or not d or not d["forms"]
                or not d.get("shuowen") or d["shuowen"][0][2]!=entry["text"] or len(entry["text"])>150):
                continue
            pool.setdefault(g,dict(head=head,quote=entry["text"],xu_id=entry["id"],catalogue_fit=d["fit"] is not None,
                labels=[LABELS[int(i)] for i in sorted(d["forms"])],**analysis))
    return desk, pool


def render_pages(fresh, desk, questions):
    if fresh:
        with sync_playwright() as pw:
            browser=pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
            tab=browser.contexts[0].new_page()
            try:
                tab.goto("http://127.0.0.1:8182/glyphs/");tab.locator("#study").wait_for()
                for i,r in enumerate(fresh):
                    r["prompt"]=questions[i%len(questions)]
                    for view in ("full","missing"):
                        d=dict(desk[r["head"]])
                        if view=="missing":d.update(origin="",definition="",shuowen=[])
                        raw=tab.evaluate("""async ([head,data])=>{
                            const {page}=await import('./desk.mjs');
                            return page({head,data,ink:Uint8Array.from(atob(data.ink),c=>c.charCodeAt(0))}).toDataURL().split(',')[1]}""",[r["head"],d])
                        r[view]=store(base64.b64decode(raw,validate=True))
            finally:tab.close()


def prepare(out=OUT, local=LOCAL, questions=TEST_QUESTIONS, prior=()):
    followup = bool(prior)
    desk, pool = dictionary_pool(prior)
    fresh=sorted(pool.values(),key=lambda r:rank(("character-chat-v2/" if followup else "character-chat/")+FAMILY(r["head"])))[:32]
    render_pages(fresh, desk, questions)
    cohorts={"fresh":fresh,"original":[read(PRIVATE/"test.json")[0]]}
    if len(fresh)<12:
        cohorts["transfer"]=[dict(r,prompt=TEST_QUESTIONS[i%4]) for i,r in enumerate(read(PRIVATE/"test.json")[1:])]
    if followup:
        cohorts["prior"]=prior
    write(local/"roster.json",cohorts)
    source = dict(eligible=len(pool),admitted={k:len(v) for k,v in cohorts.items()},
        old_catalogue_fit=sum(r["catalogue_fit"] for r in fresh),roster=sha(local/"roster.json"),
        pages={k:[dict(head=r["head"],question=r["prompt"],full=sha(r["full"]),missing=sha(r["missing"])) for r in v] for k,v in cohorts.items()},
        source=sha(__file__))
    if followup:
        write(out/"source-reservation.json",source)
    else:
        write(out/"reservation.json",dict(**source,fit=sha(out/"fit.json")))


if __name__=="__main__":
    fit()
    prepare()
