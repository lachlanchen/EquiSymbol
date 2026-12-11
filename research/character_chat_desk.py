"""Replay the original diagnostic in the ordinary chat through its visible UI."""
import base64
from pathlib import Path
from playwright.sync_api import sync_playwright

from research.character_chat_refit import LOCAL, OUT
from research.public_qa_data import sha, write
from research.vision_bridge_data import read


def replay(out, local, arm, group, head, dest):
    result=read(out/"result.json")
    assert result["qualified"]
    row=next(r for r in read(local/"roster.json")[group] if r["head"]==head)
    batch={r["view"]:r for r in read(out/(arm+".json"))["answers"] if r["group"]==group and r["head"]==head}
    dest.mkdir(parents=True,exist_ok=True)
    records={}
    with sync_playwright() as pw:
        browser=pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
        url="http://127.0.0.1:8182/?model=adaptive"
        tab=next(p for ctx in browser.contexts for p in ctx.pages if p.url==url)
        tab.goto(url)
        tab.bring_to_front()
        for view in ("missing","full"):
            tab.locator("#clear").click()
            tab.locator("#budget").select_option("96")
            tab.locator("#probabilities").check()
            source=dest/(view+"-source.png")
            source.write_bytes(Path(row[view]).read_bytes())
            tab.locator("#file").set_input_files(str(source.resolve()))
            tab.locator("#thumb").wait_for(state="visible")
            tab.locator("#question").fill(row["prompt"])
            with tab.expect_response(lambda r:r.url.endswith("/v1/chat") and r.request.method=="POST",timeout=240000) as pending:
                tab.locator("#send").click()
            response=pending.value
            if not response.ok:
                raise RuntimeError((response.status,response.text()[:350]))
            data=response.json()
            request=response.request.post_data_json
            assert len(request["messages"])==1 and request["messages"][0]["text"]==row["prompt"]
            assert base64.b64decode(request["messages"][0]["image"])==source.read_bytes()
            assert data["reading_mode"]=="character_formation" and data["choice_sha256"]==result["assets"]["choice"]
            assert data["adapter_sha256"]==result["assets"]["specialist"]
            ink=dest/(view+"-ink.png")
            ink.write_bytes(base64.b64decode(data.pop("predicted_ink_png"),validate=True))
            assert sha(ink)==batch[view]["ink"] and all(data[k]==batch[view][k] for k in ("ids","stop","text"))
            tab.wait_for_function("!document.getElementById('send').disabled")
            assert data["text"] in tab.locator("article.assistant").last.inner_text()
            assert data["symbol_probabilities"]["status"]=="verified"
            tab.locator("article.assistant").last.screenshot(path=str(dest/(view+"-reply.png")))
            tab.screenshot(path=str(dest/(view+".png")),full_page=True)
            records[view]=dict(**data,ink=sha(ink),source=sha(source),screenshot=sha(dest/(view+".png")))
    write(dest/"replay.json",dict(head=row["head"],prompt=row["prompt"],edition=row["xu_id"],
        result=sha(out/"result.json"),replies=records))


if __name__=="__main__":
    from research import character_practice_data as practice
    if (practice.OUT/"promotion.json").is_file():
        audit=read(practice.OUT/"audit.json")
        replay(practice.OUT,practice.LOCAL,"updated","fresh",audit["examples"]["first_gain"]["head"],practice.OUT/"desk/gain")
        original=read(practice.LOCAL/"roster.json")["original"][0]
        replay(practice.OUT,practice.LOCAL,"updated","original",original["head"],practice.OUT/"desk")
    else:
        original=read(LOCAL/"roster.json")["original"][0]
        replay(OUT,LOCAL,"candidate","original",original["head"],OUT/"desk")
