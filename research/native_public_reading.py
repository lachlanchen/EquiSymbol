"""Replay first grounded gains and misses on actual held articles in the public native chat."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

from research.native_copy_data import WORK as READING, reading_request
from research.native_public_browser import SITE
from research.native_glyph_data import put,read,sha
from research.public_qa_score import grade


def cases(folder):
    grounded = folder/"old-reading/result.json"
    if grounded.is_file():
        selection = read(grounded)
        weights, meta = selection["weights"], selection["receipt"]
        archive = grounded.parent/"answers.jsonl.gz"
        previous = Path("evidence/native-balanced-v1")
        parent_meta = read(previous/"selection.json")["article_replies"]
        parent_path = previous/"article-answers.jsonl.gz"
    else:
        selection = read(folder/"selection.json")
        weights, meta = selection["weights"], selection["article_replies"]
        archive = folder/"article-answers.jsonl.gz"
        original = read(READING/"selection.json")
        parent_arm = "reader" if original["qualified"] else "parent"
        parent_meta = original["outputs"][parent_arm]
        parent_path = READING/(parent_arm+"-answers.jsonl.gz")
    if meta["weights"] != weights or sha(archive) != meta["answers"]:
        raise ValueError("Reading outputs differ from selection")
    if parent_meta["weights"] != selection["parent"] or sha(parent_path) != parent_meta["answers"]:
        raise ValueError("Parent reading records differ")
    panel = read(READING/"held.json")
    if sha(READING/"held.json") != read(Path("evidence/native-glyph-v1/source-copy/data.json"))["files"]["held.json"]:
        raise ValueError("Held article panel differs")
    def load_answers(path):
        return {(r["id"],r["view"]):r for r in map(json.loads,gzip.decompress(path.read_bytes()).splitlines())}
    observed = load_answers(archive)
    parent = load_answers(parent_path)
    selected={}
    for page in panel:
        for question in page["questions"]:
            qid=question["id"]
            row=observed[qid,"original"];old=parent[qid,"original"]
            swapped=observed.get((qid,"exchanged"))
            def hit(r):
                return grade(dict(task="xquad",reply=r["text"],stop=r["stop"]),question["answers"])["hit"]
            cat=None
            if hit(row) and not hit(old) and swapped is not None and not hit(swapped):
                cat="gain"
            elif not hit(row):
                cat="miss"
            if cat:
                tag=page["lang"]+"-"+cat
                selected.setdefault(tag,(page,question,row,old,swapped))
    return weights,meta["answers"],selected


def replay(folder,destination,reading_checkpoint=False):
    weights,answers,chosen=cases(folder)
    destination.mkdir(parents=True,exist_ok=True);receipts={}
    with sync_playwright() as pw:
        browser=pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
        tab=next(p for c in browser.contexts for p in c.pages if p.url.startswith(SITE))
        url = SITE + ("?checkpoint=reading&" if reading_checkpoint else "?") + "reading=" + weights[:16]
        tab.goto(url,wait_until="domcontentloaded")
        for tag in sorted(chosen, key=lambda name: (name == "zh-gain", name)):
            page,q,row,old,swapped=chosen[tag]
            tab.locator("#clear").click()
            prompt=reading_request(page["passage"],q["question"],page["lang"])
            tab.locator("#question").fill(prompt)
            tab.locator("#limit").select_option("64")
            tab.locator("#send").click()
            answer=tab.locator("#thread article").last
            meta=answer.locator(".meta");meta.wait_for(timeout=120000)
            actual=answer.locator("p").first.text_content()
            stop="自然结束" if row["stop"]=="eos" else "达到长度上限"
            if actual!=row["text"] or weights!=meta.get_attribute("title") or stop not in meta.inner_text():
                raise ValueError((tag,actual,row["text"],meta.inner_text()))
            if row["ids"]:
                answer.locator("summary").click()
            screenshot=destination/(tag+".png")
            tab.locator("#thread").screenshot(path=str(screenshot))
            receipts[tag]=dict(id=q["id"],article=page["article"],question=q["question"],references=q["answers"],
                source=page["key"],request_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                generated=actual,stop=row["stop"],parent=old["text"],exchanged=swapped["text"] if swapped else None,
                screenshot=sha(screenshot))
    put(destination/"result.json",dict(url=url,weights=weights,archive=answers,selection="first source-dependent exact gain and first miss in each language",cases=receipts))
    print({k:(r["question"],r["generated"]) for k,r in receipts.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path);p.add_argument("destination",type=Path)
    p.add_argument("--reading-checkpoint", action="store_true")
    args=p.parse_args();replay(args.folder,args.destination,args.reading_checkpoint)
