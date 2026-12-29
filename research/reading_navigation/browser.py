"""Exercise identical printed notices through the installed quotation reader."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright
from radial.ilm.tokens import vocabulary
from equisymbol.reading_on import quote, lens
from equisymbol.document_eye import runtime, pages
from equisymbol.visual_dialogue import reading

import ilm_client
from research.reading_paper.browser import ASK, NOTICE, server
from research.reading_conversation import browser as ui, notes, integration
from . import study as s
from .study import c

PLAN = "440cc87d99ebb64186a14bdcb5efc51ede716dbffd39c2f4319ed0e5eb3e35a8"
FRONT = Path("equisymbol/document_eye")
CORE = Path("equisymbol/reading_on")
RULES = (
    "市图书馆读者指南。入馆前请确认所需资料的馆藏地点。新馆与老馆的目录已经合并，检索结果中会同时显示馆区、楼层、书架和可借状态。"
    "馆藏位置如有调整，以当日服务台提供的书架地图为准。行动不便的读者可请服务人员代为取书。图书归还以后，系统会重新核对状态，当天归还的图书可能还在分拣区。"
    "办理借书证时，请携带有效证件到一楼服务台登记。登记后可以设置查询密码，核对自己的借阅记录并修改联系方式。如有遗失，请先挂失，再办理补证手续。"
    "预约书到馆后，读者会收到取书通知。请按通知中的馆区和取书日期办理手续，无法按时到馆的读者可在个人页面取消预约，将图书留给下一位读者。"
    "外借书刊如无人预约，可以在到期以前续借。读者自带的书刊可以带入普通阅览区，请妥善保管随身物品。馆内不提供贵重物品寄存服务。"
    "古籍和地方文献需要提前登记。部分资料只有缩微胶片或电子副本，请先向参考咨询台查询。使用专用设备时，工作人员会说明操作步骤。"
    "查阅报纸合订本请写明刊名、月份和出版年份。未装订的新报纸按报刊名称摆放。为方便其他读者查找，请把读过的报纸送回原来的报架。"
    "自习区设有个人座位和小组讨论室。个人座位按到馆顺序使用，小组讨论室需要在服务台预约。讨论结束后，请关好门窗并将白板擦净，带走个人物品。"
    "少儿区为儿童和陪同家长提供亲子阅读活动。报名成功后请按通知参加。如遇临时调整，服务台会在入口和活动室外同时张贴通知。"
    "读者可在咨询台借用放大镜和耳机，使用结束后请归还。馆内电脑仅供资料查询，请及时保存文件并在离开前退出账号。"
    "请勿在阅览区使用外放设备，接听电话请移步休息区。饮用水请放在有盖的容器内，保持桌面干燥清洁。以下安排仅适用于本月。"
)
NOTE = "节假日如有变动，请查看入口公告或向服务台查询。"
assert len(RULES) > 512


def message(long, changed):
    notice = NOTICE.replace("下午四点", "下午三点") if changed else NOTICE
    return RULES + notice + NOTE if long else notice


def cli(body):
    with TemporaryDirectory() as name:
        src = Path(name) / "notice.txt"
        src.write_text(body, encoding="utf-8-sig")
        dst = Path(name) / "reading"
        p = subprocess.run(
            [
                integration.EXECUTABLE,
                ASK,
                "--document",
                str(src),
                "--mode",
                "navigate",
                "--out",
                str(dst),
            ],
            capture_output=True,
            timeout=200,
        )
        assert p.returncode == 0, p.stderr[:240]
        return integration.saved(dst)


def examine(reply):
    r = reply.record
    assert r["model"]["audit"] == quote.AUDIT
    assert r["mode"] == "navigate" and reply.complete and reply.stop == "interval"
    ink = {}
    for name in ("source", "question", "answer"):
        mask = reply.files[name + ".eqg"]
        stream = reading.opaque(mask)
        boxes = r["positions"] if name == "answer" else r["fields"][name]["boxes"]
        runtime.verify(mask, reply.files[name + ".png"], boxes, stream)
        ink[name] = stream.cells
    lo, hi = r["location"]["answer"]
    assert ink["source"][lo:hi] == ink["answer"]
    assert r["fields"]["source"]["boxes"][lo:hi] == r["boxes"]
    assert (
        reply.text is None
        or tuple(lens.paint(ch) for ch in reply.text) == ink["answer"]
    )
    return ink


def details(reply, base):
    ink = examine(reply)
    equal = {k: ink[k] == base[k] for k in ink}
    return dict(
        same=equal,
        interval=reply.record["location"],
        copy=reply.text,
        sha256=reply.record["sha256"],
        forms={k: v["form"] for k, v in reply.record["fields"].items()},
        seconds=reply.seconds,
    )


def save(tab, reply, folder):
    item = tab.locator("#thread article").last
    proofs = item.locator("button.proof")
    assert proofs.count() >= 4
    proofs.first.scroll_into_view_if_needed()
    ui.capture(tab, folder / "browser.png")
    for k in ("answer.eqg", "answer.png"):
        with tab.expect_download() as wait:
            item.locator(f'a[download="{k}"]').first.click()
        download = wait.value
        assert download.suggested_filename == k
        download.save_as(folder / k)
        assert (folder / k).read_bytes() == reply.files[k]
    for f, b in reply.files.items():
        path = folder / f
        if path.exists():
            assert path.read_bytes() == b
        else:
            path.write_bytes(b)
    (folder / "record.json").write_text(
        json.dumps(reply.record, sort_keys=True, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {f.name: c.sha(f) for f in folder.iterdir()}


def present(api, tab, folder, long, changed):
    body = message(long, changed)
    first = notes.edit(tab, body, ASK, bool(changed or long))
    expected = "三点" if changed else "四点"
    artifacts = save(tab, first, folder)
    base = examine(first)
    for k, v in (("source", body), ("question", ASK)):
        assert base[k] == tuple(map(lens.paint, v))
    ref = first.record["location"]["answer"]
    assert first.text == body[slice(*ref)]
    token = vocabulary()
    methods = [
        ("pasted", first),
        ("strings", api.ask(ASK, body, mode="navigate")),
        (
            "tokens",
            api.ask(list(token.encode(ASK)), list(token.encode(body)), mode="navigate"),
        ),
        ("file", cli(body)),
        (
            "streams",
            api.ask(
                first.files["question.eqg"], first.files["source.eqg"], mode="navigate"
            ),
        ),
        (
            "photos",
            api.ask(
                first.files["question.png"], first.files["source.png"], mode="navigate"
            ),
        ),
    ]
    results = {k: details(reply, base) for k, reply in methods}
    for key in ("streams", "photos"):
        assert results[key]["copy"] is None
    replay = api.ask(first.glyphs, body, mode="navigate")
    assert examine(replay)["question"] == base["answer"]
    ok = all(
        all(row["same"].values()) and row["interval"]["answer"] == ref
        for row in results.values()
    )
    return dict(
        same=ok,
        answers=results,
        marks=len(body),
        result=first.text,
        expected=expected,
        exact=expected == first.text,
        states_time=expected in first.text,
        files=artifacts,
        reuse=replay.record["sha256"],
    )


def tests(api, tmp):
    issues = []
    with sync_playwright() as driver:
        client = driver.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            tab = client.new_page(
                viewport=dict(width=1380, height=940),
                locale="en-US",
                accept_downloads=True,
            )
            tab.on("pageerror", lambda e: issues.append(str(e)))
            tab.on(
                "request",
                lambda r: None
                if r.url.startswith((ui.ROOT, "blob:", "data:"))
                else issues.append("external"),
            )
            assert tab.goto(ui.ROOT).ok
            tab.locator("#send:enabled").wait_for()
            tab.locator("#action").select_option("navigate")
            cases = {}
            for name in ("short", "long"):
                for change in (False, True):
                    key = name + ("-edited" if change else "-notice")
                    dst = tmp / key
                    dst.mkdir()
                    row = cases[key] = present(api, tab, dst, name == "long", change)
                    print(key, row["marks"], row["same"], row["result"], flush=True)
            assert not issues, issues
            tab.close()
            return cases
        finally:
            client.close()


def limits(api):
    observed = {}
    for p, q in (("阅" * 8193, ASK), (NOTICE, "问" * 81)):
        try:
            api.ask(q, p, mode="navigate")
        except (ilm_client.ReadingError, ValueError) as exc:
            observed[str(len(p)) + "," + str(len(q))] = type(exc).__name__
        else:
            raise AssertionError("Limit bypassed")
    body = (RULES * 16)[: 8192 - len(NOTICE)] + NOTICE
    assert len(body) == 8192
    first = api.ask(ASK, body, mode="navigate")
    res = api.ask(
        first.files["question.png"], first.files["source.png"], mode="navigate"
    )
    p = examine(first)
    assert p["source"] == tuple(lens.paint(x) for x in body)
    second = details(res, p)
    return dict(
        maximum=first.record["marks"],
        sizes=list(pages.photo(first.files["source.png"]).size),
        initial=details(first, p),
        picture=second,
        refused=observed,
        same=all(second["same"].values())
        and first.record["location"]["answer"] == res.record["location"]["answer"],
    )


def run(pid, role):
    assert role in ("cpu", "hybrid")
    cpu = role == "cpu"
    stage = role + "-application"
    tick, bind = s.begin(
        stage,
        c.check(s.A / "application.md", PLAN),
        s.path("recount"),
        s.R / "browser.py",
        FRONT / "room.js",
        FRONT / "room.css",
        FRONT / "room.py",
        FRONT / "shape_reply.py",
        FRONT / "passage_quote.py",
        FRONT / "runtime.py",
        CORE / "quote.py",
        CORE / "long_grid.py",
        CORE / "pigment.py",
        CORE / "print_grid.py",
        CORE / "print_grid.cpp",
        "research/reading_paper/browser.py",
        "research/reading_conversation/integration.py",
        "research/reading_conversation/notes.py",
        "research/reading_conversation/browser.py",
        "ilm_client.py",
        "tools/ilm-read",
        "tools/ilm",
    )
    assert int(c.cost(tick)["memory.max"]) <= 7 << 30
    s.read("recount", quote.AUDIT)
    original = server(pid, cpu)
    api = ilm_client.Reader()
    cap = api.capabilities()
    assert cap["compose"] and cap["navigate"] and bool(cap["about"]["writer"]) != cpu
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        cases = tests(api, work)
        bound = limits(api) if cpu else {}
        for key, data in cases.items():
            for filename, pin in data["files"].items():
                f = c.check(work / key / filename, pin)
                dst = s.A / (role + "-samples") / key / filename
                if dst.exists():
                    c.check(dst, pin)
                else:
                    c.install(dst, lambda fd: fd.write(f.read_bytes()))
    passed = all(x["same"] for x in cases.values()) and bound.get("same", True)
    s.publish(
        stage,
        tick,
        bind,
        model=quote.AUDIT,
        cases=cases,
        limits=bound,
        transport=passed,
        before=original,
        after=server(pid, cpu),
        companion=not cpu,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
