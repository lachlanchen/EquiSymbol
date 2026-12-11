"""Build disjoint, source-addressed page tasks for a staged optical-language update."""
import io
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from research.chat_assets import checksum
from research.vision_data import WORK, atom, digest, rank, write_manifest
from research.vision_formation_pages import excerpt
from research.vision_paths import ilm_root
from research.vision_printed_language import render
from research.vision_reference_books import LOCAL as PRIOR, OUT as ORIGINAL, epub_rows, normalize
from research.vision_reproduce import prepare

OUT = Path("evidence/multimodal/grounded-pages")
STAGE = (WORK / "grounded-page-stage").resolve()
LOCAL = STAGE / ".local/multimodal"
RUN = LOCAL / "assessment"
PARENT = "d5151fe9953de7e6ab19e2a3f9164fb9df9b76240fcbc879608ef670fe2117a7"
ABSENT = ("材料不足，不能据此作答。", "这页没有给出所问的信息。", "现有材料不足以确定答案。")
CMRC = "请根据图片里的文章回答，只写原文中最短的答案。如果图中没有依据，请说明材料不足。\n"


def load(p):
    return json.loads(p.read_text())


def rows(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def store_image(content):
    buf = io.BytesIO()
    render(content).save(buf, format="PNG")
    bits = buf.getvalue()
    key = digest(bits)
    f = WORK / "images" / key
    if f.exists():
        if checksum(f) != key:
            raise ValueError("Picture changed on disk")
    else:
        f.write_bytes(bits)
    return key


def book_sources(path, allowed, split):
    by_head = {r["head"]: r for r in epub_rows(path)}
    result = []
    with ZipFile(path) as archive:
        for item in sorted(allowed, key=lambda r: rank("pictured-practice/" + r["group"])):
            head = re.search("「(.+?)」", item["prompt"])[1]
            r = by_head[head]
            if item["answer"] != r["answer"]:
                raise ValueError("Book formation address differs")
            text = excerpt(archive, r)
            field = next(line for line in text.splitlines() if line.startswith("构成"))
            body = re.sub(r"[（(][^（）()]*[□见章][^（）()]*[）)]", "", field[2:].strip(" ：:"))
            parts = [v for v in re.findall(r"[^。！？]+[。！？]?", body) if v.strip()]
            chosen = "".join(parts[:2])
            if len(chosen) < 12 and len(parts) > 2:
                chosen += parts[2]
            if len(chosen) < 6 or "□" in chosen:
                continue
            result.append(dict(group=item["group"], address=r["address"], head=head,
                prompt=f"据图中的词条，解释「{head}」早期的字形构成。请用一两句有依据的话回答。",
                answers=[chosen], context=text, image=store_image(text), section="formation", split=split))
    return result


def articles(path, banned_titles, banned_passages):
    eligible = {}
    for article in load(path)["data"]:
        title = normalize(article["title"])
        if not title or title in banned_titles:
            continue
        for para in article["paragraphs"]:
            passage = para["context"]
            if not 100 <= len(passage) <= 520 or normalize(passage) in banned_passages:
                continue
            for q in para["qas"]:
                answers = list(dict.fromkeys(a["text"] for a in q["answers"] if a["text"] and
                    passage[a["answer_start"]:a["answer_start"]+len(a["text"])] == a["text"]))
                if not answers or not all(1 <= len(a) <= 28 for a in answers):
                    continue
                row = dict(group=digest(("cmrc/"+title).encode()), address=q["id"], prompt=CMRC+q["question"],
                           answers=answers, context=passage, section="reading")
                if title not in eligible or rank(row["address"]) < rank(eligible[title]["address"]):
                    eligible[title] = row
    result = []
    contexts = set()
    for r in sorted(eligible.values(), key=lambda r: rank("pictured-practice/"+r["group"])):
        key = normalize(r["context"])
        if key not in contexts:
            result.append(r)
            contexts.add(key)
    return result


def donor(group, i):
    row = group[i]
    for shift in range(1, len(group)):
        other = group[(i + shift) % len(group)]
        deny = [row["head"]] if "head" in row else row["answers"]
        if other["group"] != row["group"] and not any(a in other["context"] for a in deny):
            return other
    raise ValueError("No unrelated image on this split")


def examples(group):
    for i, r in enumerate(group):
        item = dict(task="new_material", group=r["group"], prompt=r["prompt"], answer=r["answers"][0],
                    image=r["image"], source="page/"+r["section"])
        yield item
        if i % 4 == 0:
            yield dict(item, image=donor(group, i)["image"], answer=ABSENT[i//4%3], source="exchange/"+r["section"])
        if r["section"] == "formation" and i % 5 == 1:
            yield {**{k:v for k,v in item.items() if k!="image"}, "answer":ABSENT[(i//5)%3], "source":"absent/formation"}


def build():
    prepare(STAGE)
    model = Path("models/vision-chat/adapter.safetensors")
    staged = STAGE / model
    if checksum(model) != PARENT:
        raise ValueError("Live parent differs from the registered checkpoint")
    if not staged.exists():
        shutil.copyfile(model, staged)
    prior_meta = load(ORIGINAL / "preparation.json")
    orig_train = PRIOR / "queue/reference-books.jsonl"
    orig_dev = PRIOR / "intake/reference-books.held.jsonl"
    book = Path.home() / "Downloads/甲骨文小字典.epub"
    if checksum(book)!=prior_meta["sources"]["epub"] or checksum(orig_train)!=prior_meta["train"]["sha256"] or checksum(orig_dev)!=prior_meta["development"]["sha256"]:
        raise ValueError("Original book or split changed")
    books, held_books = [book_sources(book, [r for r in rows(p) if r["source"]=="formation"], s)
                         for p,s in ((orig_train,"train"),(orig_dev,"dev"))]
    raw = ilm_root() / "data/raw"
    train_path, test_path = [raw/"cmrc2018"/f"cmrc2018_{s}.json" for s in ("train","dev")]
    deny_titles, deny_contexts = set(), set()
    for lang in ("zh","en"):
        for a in load(raw/"xquad"/f"xquad.{lang}.json")["data"]:
            deny_titles.add(normalize(a["title"]))
            deny_contexts.update(normalize(p["context"]) for p in a["paragraphs"])
    test = articles(test_path, deny_titles, deny_contexts)[:32]
    for a in load(test_path)["data"]:
        deny_titles.add(normalize(a["title"]))
        deny_contexts.update(normalize(p["context"]) for p in a["paragraphs"])
    train = articles(train_path, deny_titles, deny_contexts)
    dev, fit = train[:12], train[12:12+480]
    if (len(test),len(dev),len(fit)) != (32,12,480):
        raise ValueError("Insufficient distinct articles")
    for part in (test,dev,fit):
        for r in part:
            r["image"] = store_image(r["context"])
    declared = [set(r["group"] for r in group) for group in (fit+books,dev+held_books,test)]
    if any(declared[i]&declared[j] for i,j in ((0,1),(1,2),(0,2))):
        raise ValueError("A family crosses the new splits")
    manifest = list(examples(books))+list(examples(fit))
    translations = sorted((r for r in rows(WORK/"train.jsonl") if r["task"]=="translation" and r.get("image")),
                          key=lambda r:rank("page-rehearsal/"+r["group"]))[:320]
    if len(translations)!=320:
        raise ValueError("Incomplete pictured translation rehearsal")
    manifest.extend(translations)
    manifest.sort(key=lambda r: rank(r["group"]+r["source"]+r["prompt"]))
    held = list(examples(held_books))+list(examples(dev))
    train_pin = write_manifest(LOCAL/"queue/grounded-pages.jsonl",manifest)
    held_pin = write_manifest(LOCAL/"intake/grounded-pages.held.jsonl",held)
    test_rows=[{**{k:v for k,v in r.items() if k!="context"}, "donor":donor(test,i)["image"]} for i,r in enumerate(test)]
    atom(RUN/"articles.json",test_rows)
    output=dict(parent=PARENT,protocol=checksum(Path("research/vision-grounded-pages.md")),
                code=checksum(Path(__file__)),prior=checksum(ORIGINAL/"preparation.json"),cmrc=[checksum(train_path),checksum(test_path)],
                train=train_pin,validation=held_pin,conditions=dict(Counter(r["source"] for r in manifest)),
                book_training=len(books),book_development=len(held_books),article_training=len(fit),
                article_development=len(dev),article_test=len(test),held_sha=checksum(RUN/"articles.json"),
                articles=[dict(group=r["group"],address=r["address"],image=r["image"],donor=r["donor"],
                               prompt=digest(r["prompt"].encode())) for r in test_rows])
    sealed=OUT/"preparation.json"
    if sealed.exists() and load(sealed)!=output:
        raise ValueError("Prior preparation differs")
    atom(sealed,output)
    print(train_pin, held_pin, len(books), len(held_books), flush=True)


if __name__=="__main__":
    build()
