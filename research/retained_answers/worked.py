"""Use one installed reader with every supported input kind. Keep all replies."""

from pathlib import Path
from subprocess import run, PIPE, STDOUT
from time import perf_counter
import sys

from playwright.sync_api import sync_playwright
from equisymbol.glyphs import Reader
from equisymbol.compose import compose
from research.stream_camera import render
from research.visual_desk.linked import QUESTION, PHRASES
from . import study as s
from .study import c
from .survey import release

PAGE = c.BASE / "marked-evidence/example/read.json"
EARLIER = c.BASE / "visual-desk/camera.json"
EN_REF = "7f9b412fda8e5cfe3e4cfce25a4c7a0ea9b13c267bd65f7f6f82c8e43f9c8ca1"
PHOTO_REF = "48af4c5e558a25ae73cfdcd1b8216345fd3253287c415df67af2d3122bf3b1fe"
ENTRY = Path("tools/ilm-glyphs")
ZH = (
    "在留出的147张扫描件中，共有51个企业标识。，适配后的阅读器有109张读对了票面总额。"
    "五字段阅读器读对了66张。在同一批照片上，57个错误变成正确，14个原本正确的总额变成错误。"
    "以企业标识为单位重采样，差值为29.3个百分点（95%区间为10.4至50.0）。"
    "给每个企业标识相等的权重后，两种阅读器的正确率分别为41.9%和72.5%。"
    "划分数据时使用了ICDAR 2019 SROIE的训练部分。不同分店的企业名称写法可能有差异。"
    "本研究没有使用SROIE官方测试标签或这些扫描件上缺失的四个字段标签。"
)
QUESTIONS_ZH = (
    "留出了多少张扫描件？",
    "共有多少个企业标识？",
    "适配后的阅读器读对了多少张的总额？",
    "五字段阅读器读对了多少张的总额？",
    "文中提到了哪一年？",
    "适配后的阅读器比五字段阅读器多读对了多少张的总额？",
    "第一家企业叫什么名字？",
)
JOIN_ZH = (
    "适配后的阅读器读对了",
    "张的总额。五字段阅读器读对了",
    "张的总额。",
)
EXPECTED = ("147", "51", "109", "66", "2019", "43", None)


def source(lang):
    if lang == "zh":
        return ZH, QUESTIONS_ZH, JOIN_ZH
    example = c.read(PAGE, EN_REF)
    qs = [t["question"]["text"] for t in example["turns"]]
    qs[3] = "How many totals did the five-field reader get right?"
    assert len(qs) == 5
    return (
        example["page"]["text"],
        (*qs, QUESTION, "What was the name of the first company?"),
        PHRASES,
    )


def capture(root):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            page = render.open_face(browser, "page")
            for lang in ("en", "zh"):
                folder = root / lang
                folder.mkdir()
                body, questions, join = source(lang)
                c.save(
                    folder / "input.json",
                    dict(page=body, questions=questions, join=join),
                )
                page.locator("main").evaluate(
                    "(e,l)=>e.lang=l", "zh-CN" if lang == "zh" else "en"
                )
                for i, text in enumerate((body, *questions)):
                    photo, layout, err = render.capture(page, text)
                    assert err is None and layout
                    (folder / ("page.png" if i == 0 else f"q{i}.png")).write_bytes(
                        photo
                    )
        finally:
            browser.close()


def describe(v):
    answer = v.answer
    return dict(
        action=v.record["action"],
        locations=v.record["locations"],
        gate=v.record["gate"],
        text=answer.text if answer is not None else None,
        packet=None if answer is None else c.digest(answer.eqg),
        page=c.digest(v.page.eqg),
        question=c.digest(v.strips["question"].eqg),
        changed=v.record["changed"],
        png=None if answer is None else c.digest(answer.png),
    )


def keep(work, dest, v, row):
    v.save(work)
    r = c.read(work / "record.json")
    assert row["action"] == r["action"] and r["locations"] == row["locations"]
    if v.answer is not None:
        for ext in ("png", "eqg"):
            blob = (work / ("answer." + ext)).read_bytes()
            assert blob == getattr(v.answer, ext)
            if dest is not None:
                (dest / (work.name + "." + ext)).write_bytes(blob)


def invoke(dest, folder, v):
    cli = Path.home() / ".local/bin/ilm-glyphs"
    assert cli.resolve(strict=True) == ENTRY.resolve(strict=True)
    t = perf_counter()
    proc = run(
        [
            cli,
            "ask",
            "--reader",
            "unified",
            "--page-file",
            str(folder / "page.png"),
            "--question-file",
            str(folder / "q1.png"),
            "--out",
            str(dest),
        ],
        stdin=None,
        stdout=PIPE,
        stderr=STDOUT,
        timeout=185,
    )
    if proc.returncode:
        raise RuntimeError(proc.stdout[-900:])
    elapsed = perf_counter() - t
    rec = c.read(dest / "record.json")
    assert (
        rec["action"] == v.record["action"]
        and rec["locations"] == v.record["locations"]
    )
    for name, strip in (
        ("page", v.page),
        ("question", v.strips["question"]),
        ("answer", v.answer),
    ):
        if strip is None:
            assert not (dest / (name + ".eqg")).exists()
            continue
        for ext in ("eqg", "png"):
            assert (dest / (name + "." + ext)).read_bytes() == getattr(strip, ext)
    return dict(seconds=elapsed, record=c.sha(dest / "record.json"), exact=True)


def grade(row, target):
    if row.get("failed"):
        return False
    if target is None:
        return row["action"] == "declined" and row["packet"] is None
    return row["packet"] is not None and row["text"] == target


def chain(reader, folder, work, mode, inputs, words, answers):
    a, b = answers[2:4]
    if (
        inputs[5][1] is None
        or a is None
        or b is None
        or a.answer is None
        or b.answer is None
    ):
        return dict(failed="No two accepted answers")
    x, y = a.answer.eqg, b.answer.eqg
    sheet = compose(words[0], x, words[1], y, words[2])
    assert sheet.part(1).eqg == x and sheet.part(3).eqg == y
    v = reader.ask(sheet.page.eqg, inputs[5][1])
    row = describe(v)
    assert row["page"] == c.digest(sheet.page.eqg)
    keep(work / (mode + "-joined"), folder if mode == "picture" else None, v, row)
    if mode == "picture":
        (folder / "joined.eqg").write_bytes(sheet.page.eqg)
        (folder / "joined.png").write_bytes(sheet.page.png)
    spans = sorted((loc["start"], loc["stop"]) for loc in row["locations"])
    return dict(
        **row,
        parts=[c.digest(x), c.digest(y)],
        edges=list(sheet.boundaries),
        calculated=grade(row, "43")
        and row["action"] == "difference"
        and spans == [tuple(sheet.boundaries[1:3]), tuple(sheet.boundaries[3:5])],
    )


def examine(reader, lang, root, work):
    folder, w = root / lang, work / lang
    w.mkdir()
    data = c.read(folder / "input.json")
    page = data["page"]
    qs = data["questions"]
    typed = None
    results = {}
    for name in ("typed", "eqg", "ids", "picture"):
        if name == "picture":
            inputs = [
                (folder / "page.png", folder / f"q{i+1}.png") for i in range(len(qs))
            ]
        elif name == "typed":
            inputs = [(page, q) for q in qs]
        else:
            inputs = [
                (None, None)
                if v is None
                else (getattr(v.page, name), getattr(v.strips["question"], name))
                for v in typed
            ]
        runs, reply = [], []
        for i, (paper, q) in enumerate(inputs):
            if paper is None or q is None:
                runs.append(dict(failed="Unavailable input"))
                reply.append(None)
                continue
            t = perf_counter()
            try:
                v = reader.ask(paper, q)
            except ValueError as err:
                runs.append(dict(failed=str(err)))
                reply.append(None)
                continue
            row = dict(**describe(v), seconds=perf_counter() - t)
            keep(
                w / (name + str(i + 1)),
                folder if name in ("typed", "picture") else None,
                v,
                row,
            )
            if name == "typed":
                if i == 0:
                    (folder / "page.eqg").write_bytes(v.page.eqg)
                (folder / f"q{i+1}.eqg").write_bytes(v.strips["question"].eqg)
            runs.append(row)
            reply.append(v)
        if name == "typed":
            typed = reply
        if name == "picture":
            assert reply[0] is not None
            cli = invoke(w / "cli", folder, reply[0])
        try:
            follow = chain(reader, folder, w, name, inputs, data["join"], reply)
        except ValueError as e:
            follow = dict(failed=str(e))
        hits = [grade(row, g) for row, g in zip(runs, EXPECTED, strict=True)]
        results[name] = dict(rows=runs, hits=hits, right=sum(hits), follow=follow)
        print(lang, name, sum(hits), follow.get("calculated"), flush=True)
    for key in ("ids", "eqg"):

        def signature(r):
            return tuple(
                r.get(k)
                for k in (
                    "page",
                    "question",
                    "action",
                    "locations",
                    "packet",
                    "png",
                    "failed",
                )
            )

        results[key]["typed_replay"] = sum(
            "failed" not in y and signature(x) == signature(y)
            for x, y in zip(results["typed"]["rows"], results[key]["rows"], strict=True)
        )
    return dict(**results, cli=cli)


def main(pin, tag):
    assert tag.isalnum()
    root, work = s.A / "example", s.W / tag
    t, bind = s.begin(
        "worked",
        s.A / "worked.md",
        c.check(s.path("application"), pin),
        s.R / "survey.py",
        s.R / "worked.py",
        s.E / "glyphs.py",
        s.E / "compose.py",
        s.E / "day/unified_answers.py",
        s.E / "day/workbook.py",
        s.E / "day/workbook_models.py",
        "research/visual_desk/linked.py",
        "research/stream_camera/render.py",
        ENTRY,
        c.check(PAGE, EN_REF),
        c.check(EARLIER, PHOTO_REF),
    )
    fit = release(pin)
    work.mkdir()
    local = work / "example"
    local.mkdir()
    capture(local)
    reader = Reader("unified")
    result = {lang: examine(reader, lang, local, work) for lang in ("en", "zh")}
    assert sum(p.stat().st_size for p in work.rglob("*") if p.is_file()) <= 300 << 20
    assert c.cost(t)["wall_s"] <= 45 * 60 and not root.exists()
    local.rename(root)
    s.finish(
        "worked",
        t,
        bind,
        example=tag,
        files=c.pins(sorted(root.rglob("*.*"))),
        language=result,
        targets=EXPECTED,
        installed=pin,
        fit=fit,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
