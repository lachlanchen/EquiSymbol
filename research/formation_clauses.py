"""Intact and omitted evidence in original Shuowen entries beyond the two earlier patterns."""
import argparse
import base64
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from research.long_vision_data import RUN, checksum, digest, json_out
from research.vision_paths import ilm_root

DIR=RUN/"edition-clauses"
QUESTIONS=("图片上这个字怎么构成？请给出字头和《说文》的依据。", "读图说明这个字的构形，可以引用原书。",
           "这个字的字形怎么理解？请按图中的条目回答。", "请识别字头，再读出这条《说文》的构形说明。")


def prepare():
    from playwright.sync_api import sync_playwright
    from research.formation_views import DATA, FAMILY, FOLDER, LOCAL, PUBLIC, edition
    DIR.mkdir(exist_ok=True)
    if (DIR/"seal.json").is_file(): return
    excluded={FAMILY("休")}
    for path in (DATA/"train.json",DATA/"test.json",FOLDER/"rows.json",RUN.parent/"historical-glyph/natural-formation/test.json"):
        excluded.update(FAMILY(r["head"]) for r in json.loads(path.read_bytes()))
    for path in (LOCAL/"queue/reference-books.jsonl",LOCAL/"reference-books/formation-test.jsonl",LOCAL/"intake/reference-books.held.jsonl"):
        for line in path.read_text().splitlines():
            r=json.loads(line)
            excluded.update(FAMILY(h) for h in re.findall("「(.)」",r["prompt"]))
            if r.get("image"): excluded.add(FAMILY(r["answer"].split("。")[0]))
    for name in ("reading","dual"):
        excluded.update(FAMILY(r["head"]) for r in json.loads((PUBLIC/(name+"-sources.json")).read_bytes())["cases"])
    # Only exclusion IDs are used from the terminal reservation.
    excluded.update(FAMILY(r["head"]) for r in json.loads((RUN/"review/rows.json").read_bytes()) if "head" in r)
    desk={k:v for f in sorted(Path("docs/glyphs/sources").glob("*.json")) for k,v in json.loads(f.read_bytes()).items()}
    lexicon=ilm_root()/"datasets/ilm_etym/zh/shuowen.jsonl.gz"
    candidates={}
    for line in gzip.open(lexicon,"rt"):
        r=json.loads(line);head=r["char"];g=FAMILY(head);d=desk.get(head);text=r["text"]
        if g in excluded or not d or not d["forms"] or not d.get("shuowen") or d["shuowen"][0][2]!=text or len(text)>150: continue
        if edition(r) or re.search("[聲声]",text): continue
        clauses=re.findall(r"(?:^|[。；])([从從][^。；]{1,28})(?=[。；]|$)",text)
        if len(clauses)!=1: continue
        candidates.setdefault(g,dict(head=head,group=g,clause=clauses[0],quote=text,xu_id=r["id"]))
    order=sorted(candidates,key=lambda g:digest("long-edition-clauses/"+g))
    if len(order)<128: raise ValueError(len(order))
    dev=set(order[:32]);train=[];held=[]
    with sync_playwright() as p:
        c=p.chromium.connect_over_cdp("http://127.0.0.1:9478").contexts[0]
        original=next(t for t in c.pages if t.url.startswith("http://127.0.0.1:8182/"))
        tab=c.new_page()
        try:
            tab.goto("http://127.0.0.1:8182/glyphs/");tab.locator("#study").wait_for()
            for i,g in enumerate(order):
                r=candidates[g];head=r["head"]
                for absent in ([False,True] if g in dev or i%5==0 else [False]):
                    d=dict(desk[head])
                    if absent: d.update(origin="",definition="",shuowen=[])
                    raw=tab.evaluate("""async ([head,data])=>{const {page}=await import('./desk.mjs');
                        return page({head,data,ink:Uint8Array.from(atob(data.ink),c=>c.charCodeAt(0))}).toDataURL().split(',')[1]}""",[head,d])
                    b=base64.b64decode(raw,validate=True);sha=hashlib.sha256(b).hexdigest();path=DIR/(sha+".png")
                    path.write_bytes(b)
                    if absent: answer=f"字头是「{head}」。图中没有《说文》释文，无法据此确定构形。"
                    else: answer=f"字头是「{head}」。《说文》原文说「{r['clause']}」。"
                    q=("图上是什么字？书里怎样解释它的构形？请给出图中的依据。" if g in dev else QUESTIONS[i%len(QUESTIONS)])
                    (held if g in dev else train).append(dict(r,path=str(path),image_sha=sha,prompt=q,answer=answer,absent=absent))
        finally:
            tab.close();original.bring_to_front()
    assert not {r["group"] for r in train}&dev
    for split,rows in [("train",train),("development",held)]:
        json_out(DIR/(split+".json"),rows)
    json_out(DIR/"seal.json",dict(train=checksum(DIR/"train.json"),development=checksum(DIR/"development.json"),
             lexicon=checksum(lexicon), code=checksum(Path(__file__)), groups=len(order),train_rows=len(train),train_groups=len(order)-len(dev),
             dev_rows=len(held),development_groups=len(dev),excluded_families=len(excluded),withheld_example="休"))


def grade(row,reply):
    from research.formation_views import FAMILY
    s=FAMILY(re.sub(r"[\s。；「」『』《》*，、：\u200b]","",reply))
    head=FAMILY(row["head"]) in s
    abstains=bool(re.search("没有|未见|未提供|无法|未给|缺少|看不到|未收录",s))
    clause=FAMILY(re.sub(r"[\s。；，、：]","",row["clause"])) in s
    return dict(head=head,clause=clause,abstains=abstains,
                correct=head and (abstains and not clause if row["absent"] else clause and not abstains))


def evaluate(chat,step):
    from research.long_vision_data import image
    rows=json.loads((DIR/"development.json").read_bytes());out=[]
    for r in rows:
        p=Path(r["path"])
        if checksum(p)!=r["image_sha"]: raise RuntimeError("Development card changed")
        reply=chat.answer(r["prompt"],image(r),80)
        out.append(dict(group=r["group"],absent=r["absent"],text=reply["text"],stop=reply["stop"],**grade(r,reply["text"])))
    json_out(DIR/f"dev-{step:08d}.json",dict(step=step,rows=out,correct=dict(Counter("missing" if r["absent"] else "intact" for r in out if r["correct"])),
             correct_pairs=sum(all(r["correct"] for r in out if r["group"]==h) for h in {r["group"] for r in out})))


if __name__=="__main__":
    prepare()
