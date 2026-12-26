"""Read a change of venue through the installed browser on two kinds of paper.

Start a local reading_table with --layout. This is an authored demonstration.
Every answer and request is retained, including failed predictions.
"""

from base64 import b64decode
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image
from playwright.sync_api import sync_playwright
from equisymbol.visual_dialogue import print_run, reading
from radial.stream_folio import png
from . import select

TEXT = """图书馆临时开放安排
受道路维修影响，本周六调整出入口。
借书、还书请从{}进入，服务时间不变。
领取预约的资料请走{}，到二楼登记。
还书箱移至南门外，全天开放。
周日恢复原有安排，所有出入口正常开放。"""
ASK = (
    "周六要进馆还书，应该走哪个门？只写门名。",
    "周六去领预约资料，应该走哪个门？只写门名。",
)
DOORS = ("东门", "西门")


def inputs():
    for face in ("square", "jpeg"):
        for flip in (0, 1):
            notice = TEXT.format(*DOORS[:: 1 - 2 * flip])
            sheet = select.image(notice, face)
            for i, q in enumerate(ASK):
                yield dict(face=face, flip=flip, which=i, question=q), sheet


def write(out, name, payload):
    with (out / name).open("xb") as f:
        f.write(payload)
    return hashlib.sha256(payload).hexdigest()


def wait(p, errors):
    p.locator("#reset:enabled").wait_for()
    if notice := p.locator("#notice").inner_text():
        raise ValueError(notice)
    assert not errors, errors


def trial(tab, folder, row, im, restore, errors):
    folder.mkdir()
    ui = tab.locator
    ui("#reset:enabled").click()
    wait(tab, errors)
    paper = write(folder, "notice.png", png(im))
    with tab.expect_response(
        lambda r: r.url.endswith("/turn") and r.request.post_data_json["op"] == "put"
    ) as reply:
        ui("#file").set_input_files(str((folder / "notice.png").resolve()))
    wait(tab, errors)
    assert reply.value.ok
    msg = json.loads(
        tab.evaluate("async()=>await window.putReceipt").strip().splitlines()[-1]
    )
    attached = msg["view"]
    plan = attached["layout"]
    assert plan["original"] == list(im.size)
    acted = bool(attached.get("spacing"))
    assert acted == (plan["view"] != "unchanged")
    if restore and acted:
        assert ui("#respace").get_attribute("aria-pressed") == "true"
        ui("#respace").click()
        wait(tab, errors)
    assert (ui("#respace").get_attribute("aria-pressed") == "true") == bool(
        acted and not restore
    )
    ui("#query").fill(row["question"])
    start = perf_counter()
    with tab.expect_response(
        lambda r: r.url.endswith("/turn") and r.request.post_data_json["op"] == "write"
    ) as reply:
        ui("#send:enabled").click()
    wait(tab, errors)
    wall = perf_counter() - start
    assert reply.value.ok
    data = json.loads(
        tab.evaluate("async()=>await window.answerReceipt").strip().splitlines()[-1]
    )
    assert data["event"] == "done"
    result = data["answer"]
    assert result["arm"] == "original" and result["mode"] == "ask"
    assert not result["trace"].get("reference_action")
    if not restore:
        assert result["trace"]["layout_decision"]["page"] == plan
    packet = b64decode(result["stream"])
    cells = reading.opaque(packet)
    assert cells.fingerprint == result["hash"]
    bitmap = b64decode(result["png"])
    with Image.open(BytesIO(bitmap)) as shown:
        assert print_run.recover(shown, result["trace"]["boxes"]) == cells
    pic = write(folder, "answer.png", bitmap)
    digest = write(folder, "answer.eqg", packet)
    if not restore:
        tab.screenshot(path=str(folder / "window.png"), full_page=True)
    return row | dict(
        seconds=wall,
        restored=restore,
        acted=acted,
        layout=plan,
        complete=result["complete"],
        stop=result["stop"],
        text=result["text"],
        packet=digest,
        answer=pic,
        source=paper,
        cells=len(cells),
    )


def main(directory, port="8198"):
    dest = Path(directory)
    dest.mkdir(mode=0o700, parents=True)
    log = []
    errors = []
    with sync_playwright() as api:
        browser = api.chromium.launch(headless=True, args=["--disable-gpu"])
        try:
            tab = browser.new_page(
                viewport={"width": 1320, "height": 960}, locale="zh-CN"
            )
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.set_default_timeout(60000)
            # Read the same NDJSON response as the page even when Chromium
            # drops the completed stream from its network resource cache.
            tab.add_init_script("""(() => {
             const real = window.fetch.bind(window);
             window.fetch=async (path, opts) => {
               const result=await real(path,opts);
               if(path==='/turn') {
                 const {op}=JSON.parse(opts.body);
                 if (op==='put') window.putReceipt=result.clone().text();
                 if (op==='write') window.answerReceipt=result.clone().text();
               }
               return result;
             }
            })();""")
            tab.goto("http://127.0.0.1:" + str(int(port)) + "/")
            tab.locator("#device.ready").wait_for()
            for r, paper in inputs():
                for undo in (False, True):
                    name = "q%02d" % len(log)
                    result = trial(tab, dest / name, r, paper, undo, errors)
                    log.append(result | dict(name=name))
                    print(
                        name,
                        result["layout"]["view"],
                        result["stop"],
                        round(result["seconds"], 3),
                        flush=True,
                    )
            tab.close()
        finally:
            browser.close()
    assert len(log) == 16
    for r in log:
        r["expected"] = DOORS[r["flip"] ^ r["which"]]
        r["exact"] = bool(r["complete"] and r["text"].strip() == r["expected"])
    total = [sum(r["exact"] for r in log if r["restored"] == v) for v in (False, True)]
    report = dict(
        kind="authored demonstration",
        source=TEXT,
        ordered=log,
        automatic=total[0],
        raw=total[1],
    )
    print(
        write(
            dest,
            "result.json",
            json.dumps(report, ensure_ascii=False, indent=2).encode(),
        ),
        total,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
