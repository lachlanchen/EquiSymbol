"""Exercise the deployed static application in an existing project-owned Chrome."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urljoin

from playwright.sync_api import sync_playwright

PROMPT = "On the moon, a small mouse planted a seed."


def check(url,cdp,folder):
    folder.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as p:
        browser=p.chromium.connect_over_cdp(cdp)
        context=browser.contexts[0]
        tab=next((page for page in context.pages if "EquiSymbol" in page.url or ":8180" in page.url),None)
        if tab is None:
            tab=context.new_page()
        tab.bring_to_front()
        tab.goto(url,wait_until="domcontentloaded")
        tab.wait_for_selector("#samplePrompt option",state="attached",timeout=45000)
        tab.locator("#comparison summary").click()
        assert tab.locator("#samples article").count()==3 and tab.locator("#scores tr").count()==3
        first=tab.locator("#samples").inner_text()
        tab.locator("#samplePrompt").select_option("1")
        assert first!=tab.locator("#samples").inner_text()
        tab.locator("#comparison summary").click()
        tab.locator("#language").click()
        assert tab.locator("h1").inner_text()=="Start a little story."
        tab.locator("#language").click()
        tab.set_viewport_size({"width":390,"height":844})
        assert tab.evaluate("document.documentElement.scrollWidth<=innerWidth")
        tab.set_viewport_size({"width":1440,"height":900})
        tab.locator("[data-preset='2']").click()
        assert tab.locator("#prompt").input_value()==PROMPT
        runs=[]
        for i in range(2):
            start=time.monotonic()
            tab.locator("#generate").click()
            tab.wait_for_function('!document.querySelector("#generate").disabled',timeout=120000)
            output=tab.locator("#story").inner_text()
            status=tab.locator("#status").inner_text()
            assert output.strip() and status in ("模型已结束故事","已到本轮长度上限")
            runs.append(dict(output=output,status=status,count=tab.locator("#counter").inner_text(),
                             seconds=time.monotonic()-start))
        assert runs[0]["output"]==runs[1]["output"]
        tab.locator("#generate").click()
        tab.locator("#stop").click()
        assert tab.locator("#status").inner_text()=="已停止" and tab.locator("#generate").is_enabled()
        tab.locator("#generate").click()
        tab.wait_for_function('!document.querySelector("#generate").disabled',timeout=120000)
        assert tab.locator("#story").inner_text()==runs[0]["output"]
        continuation=None
        if status=="已到本轮长度上限":
            initial=tab.locator("#story").inner_text()
            tab.locator("#resume").click()
            tab.wait_for_function('!document.querySelector("#generate").disabled',timeout=120000)
            whole=tab.locator("#story").inner_text()
            assert whole.startswith(initial)
            end=tab.locator("#status").inner_text()
            assert len(whole)>len(initial) or end=="模型已结束故事"
            continuation=dict(output=whole,status=end,count=tab.locator("#counter").inner_text())
        tab.evaluate("window.scrollTo(0,0)")
        tab.screenshot(path=str(folder/"playground.png"))
        manifest=context.request.get(urljoin(url,"model/release.json"),headers={"Cache-Control":"no-cache"}).json()
        assert tab.locator("#story").get_attribute("data-weights")==manifest["files"]["story.safetensors"]
        for name,digest in manifest["files"].items():
            asset=context.request.get(urljoin(url,"model/"+name)+"?version="+digest,timeout=90000)
            assert asset.ok and hashlib.sha256(asset.body()).hexdigest()==digest
        receipt=dict(url=url,arm=manifest["arm"],parameters=manifest["parameters"],step=manifest["step"],
           weights_sha256=manifest["files"]["story.safetensors"],browser=browser.version,
           prompt=PROMPT,runs=runs,temperature=.8,seed=23,mobile_width=390,same_after_cancel=True,
           continuation=continuation,screenshot=hashlib.sha256((folder/"playground.png").read_bytes()).hexdigest())
        (folder/"playground.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    cl=argparse.ArgumentParser()
    cl.add_argument("url"); cl.add_argument("directory",type=Path)
    cl.add_argument("--cdp",default="http://127.0.0.1:9478")
    a=cl.parse_args();check(a.url,a.cdp,a.directory)
