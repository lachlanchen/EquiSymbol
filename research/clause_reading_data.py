"""Source-disjoint typeset excerpts with and without a genuine formation clause."""
import base64
import gzip
import json
import re

from playwright.sync_api import sync_playwright

from research import character_chat_data as original, character_chat_refit as released
from research import character_practice_data as previous
from research.formation_views import FAMILY, rank, store
from research.public_qa_data import sha, write
from research.vision_bridge_data import read
from research.vision_paths import ilm_root

OUT = previous.OUT.with_name("character-clause-reading")
LOCAL = previous.LOCAL.with_name("character-clause-reading")
WEIGHT = previous.WEIGHT.with_name("clause-character.safetensors")
BOOK = ilm_root() / "datasets/ilm_etym/zh/shuowen_duan_notes.jsonl.gz"
QUESTIONS = (
    "请根据这页字书分析这个字的构形。哪个部件表义，哪个表音？图上收录了哪些书体？",
    "图里这字的形旁和声旁分别是什么？请列出图示的古文字类别，资料不足时请说明。",
    "What does the pictured dictionary entry say about the character's formation and historical forms? Give the semantic and phonetic components if visible. Answer in Chinese.",
    "读图说说这个字的来历。哪些部件提示字义和读音？列出图中的书体类别。",
)
DRAW = """async ([head,data,opening,clause])=>{
  const {page} = await import('./desk.mjs');
  const original = page({head,data,ink:Uint8Array.from(atob(data.ink),c=>c.charCodeAt(0))});
  const c=document.createElement('canvas'); c.width=920; c.height=390;
  const ctx=c.getContext('2d');
  ctx.fillStyle='white';ctx.fillRect(0,0,920,390);
  ctx.drawImage(original,0,0,920,277,0,0,920,277);
  ctx.fillStyle='black';ctx.font='22px sans-serif';
  ctx.fillText('段玉裁《說文解字注》節錄',25,307);
  ctx.font='26px sans-serif';
  function excerpt(text){
    ctx.fillStyle='white';ctx.fillRect(0,314,920,76);ctx.fillStyle='black';
    let line='',y=349;
    for(const ch of text){
      if(ctx.measureText(line+ch).width>865){ctx.fillText(line,25,y);line='';y+=32;}
      line+=ch;
    }
    if(y>381)throw Error('Clipped quotation');
    ctx.fillText(line,25,y);
    return c.toDataURL().split(',')[1];
  }
  return [excerpt(opening+clause),excerpt(opening),original.toDataURL().split(',')[1]];
}"""


def candidates():
    old = read(released.LOCAL / "roster.json")
    blocked = old["fresh"] + old["prior"] + read(previous.LOCAL / "train.json") + read(previous.LOCAL / "roster.json")["fresh"]
    desk, pool = original.dictionary_pool(blocked)
    entries = {}
    with gzip.open(BOOK, "rt") as lines:
        for entry in map(json.loads, lines):
            head = entry["char"]
            family = FAMILY(head)
            row = pool.get(family)
            if not row or row["head"] != head or not entry["notes"]:
                continue
            segments = [n["text"] for n in entry["notes"]]
            opening = segments[0]
            if not opening or len(opening) > 32 or re.search("[从從聲象形]", opening):
                continue
            expression = "[从從]" + re.escape(row["semantic"]) + "[。、，]?" + re.escape(row["phonetic"]) + "聲。"
            matches = [i for i, text in enumerate(segments[1:], 1) if re.fullmatch(expression, text)]
            if len(matches) == 1:
                i = matches[0]
                entries.setdefault(family, dict(row, duan_id=entry["id"], segment=i, opening=opening, clause=segments[i]))
    return desk, entries


def render(duan, xu, held, desk):
    train_questions = sorted(set(original.TRAIN_Q + original.POSITIVE + released.EXPLANATIONS), key=rank)
    assert not set(QUESTIONS).intersection(train_questions)
    with sync_playwright() as pw:
        browser = pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
        tab = browser.contexts[0].new_page()
        try:
            tab.goto("http://127.0.0.1:8182/glyphs/")
            tab.locator("#study").wait_for()
            for group, rows in (("held", held), ("train", duan)):
                prompts = QUESTIONS if group == "held" else train_questions
                for i, row in enumerate(rows):
                    row["prompt"] = prompts[i % len(prompts)]
                    data = desk[row["head"]]
                    full, partial, xu_full = tab.evaluate(DRAW, [row["head"], data, row["opening"], row["clause"]])
                    row["duan_full"], row["duan_partial"] = [store(base64.b64decode(p, validate=True)) for p in (full, partial)]
                    if group == "held":
                        row["xu_render_sha"] = sha(store(base64.b64decode(xu_full, validate=True)))
        finally:
            tab.close()
    original.render_pages(held, desk, QUESTIONS)
    assert all(r["xu_render_sha"] == sha(r["full"]) for r in held)
    original.render_pages(xu, desk, train_questions)


def prepare():
    if (OUT / "reservation.json").exists():
        raise FileExistsError("Roster already frozen")
    desk, pool = candidates()
    ordered = sorted(pool, key=lambda h: rank("clause-held/" + h))
    held = [pool[h] for h in ordered[:48]]
    remaining = sorted(ordered[48:], key=lambda h: rank("clause-fit/" + h))
    duan = [pool[h] for h in remaining[:768]]
    xu = [pool[h] for h in remaining[768:1024]]
    assert len({FAMILY(r["head"]) for r in held + duan + xu}) == 1072
    render(duan, xu, held, desk)
    training = []
    for rows, views in ((duan, ("duan_full", "duan_partial")), (xu, ("full", "missing"))):
        for r in rows:
            stages = "图中收录：" + "、".join(r["labels"]) + "。"
            for view in views:
                if view.endswith("full"):
                    answer = f"「{r['semantic']}」表义，「{r['phonetic']}」表音。"
                elif view == "missing":
                    answer = "图中没有《说文》释文，无法据此确定构形。"
                else:
                    answer = "节录给出了释义，但没有说明构件的作用，无法据此确定形旁和声旁。"
                training.append(dict(head=r["head"], view=view, path=r[view], prompt=r["prompt"], answer=answer+stages))
    training.sort(key=lambda r: rank("clause-batch/"+r["head"]+"/"+r["view"]))
    write(LOCAL / "train.json", training)
    write(LOCAL / "held.json", held)
    held_rows = [dict(head=r["head"], prompt=r["prompt"], duan_id=r["duan_id"], segment=r["segment"],
                      **{v:sha(r[v]) for v in ("duan_full","duan_partial","full","missing")}) for r in held]
    fit_rows = [dict(head=r["head"],view=r["view"],image=sha(r["path"])) for r in training]
    assert not {r["image"] for r in fit_rows} & {r[v] for r in held_rows for v in ("duan_full","duan_partial","full","missing")}
    write(OUT / "reservation.json", dict(eligible=len(pool), source=sha(BOOK), implementation=sha(__file__),
          protocol=sha(OUT/"protocol.md"), previous=sha(previous.OUT/"result.json"), parent=sha(previous.WEIGHT),
          train=sha(LOCAL/"train.json"), roster=sha(LOCAL/"held.json"), fit_rows=fit_rows, held=held_rows))
    print("Reserved",len(held),"test heads and",len(training),"training pages",flush=True)


if __name__ == "__main__":
    prepare()
