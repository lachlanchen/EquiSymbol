"""Adapt question wording on frozen training families, then test on newly reserved heads."""

import argparse
import base64
import fcntl
import gzip
import json
import multiprocessing
import re
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from playwright.sync_api import sync_playwright

from research.chat_assets import checksum
from research.formation_views import (
    DATA,
    REPORT,
    WEIGHT,
    QUESTION,
    FAMILY,
    LABELS,
    edition,
    rank,
    store,
)
from research.historical_bilingual import FOLDER, PUBLIC, normalized, read
from research.score_formation_views import grade
from research.vision_data import atom
from research.vision_paths import ilm_root, gpu_lock
from research.vision_reference_books import LOCAL
from radial.vision_chat import VisionChat

PRIVATE = DATA.parent / "natural-formation"
RESULT = REPORT.parent / "natural-formation"
NEW = WEIGHT.with_name("natural-formation.safetensors")
TRAIN_Q = (
    "这个字怎么造出来的？说一下古书的根据，也列一下图片中收了哪几种写法。",
    "看图讲讲这个字的构形和已有的字形材料。哪部分管意思，哪部分管读音？象形的话像什么？",
    "古人为什么这样写这个字？按本页的解释回答，告诉我还展示了哪些时期的字形。",
    "我想弄懂图片里的这个字。解释形旁、声旁或象形，再列图示的书体；没写的请说明。",
    "这张字书资料可以告诉我们什么？请简述造字依据以及能够看到的字形类别。",
    "请读图说明：一，这个字的字形来历；二，页中列了哪些历史字形。不要推测。",
    "这个字是什么构造？说清部件各自做什么，或描绘了什么，再报出图里的类别。",
    "这页里的汉字怎么来的呀，能讲给我听吗？也请把实际展示的古文字写法列出来。",
    "Explain in Chinese how the cited entry analyses this character and list the script categories shown. Say when the text is missing.",
    "看图谈谈造字的含义和读音线索，再说说能看到哪几个字形阶段。",
    "从这一页能读出字的构造吗？分清谁表示意义、谁提示发音，或者说像什么东西；还收了哪些写法？",
    "帮我读这张图里的汉字。先讲书里的构形依据，再讲页面的字形类别。有缺失请指出。",
)
TEST_Q = (
    "我在学这个汉字。照这页的说法，它的造字理据是什么？顺便告诉我页上画了哪几类古文字。",
    "给我讲讲这个字为何写成这样吧。如果构件各有用途，把分工讲明白；最后把图示年代类别列全。",
    "能把这一页说给初学者听吗？我想知道它描画什么或如何兼顾声音和意思，以及这里展示的各种写法。",
    "读图回答两个小问题：书里怎样解释字形的由来？这份材料展示的是哪些书体？",
)


def prepare():
    PRIVATE.mkdir(parents=True, exist_ok=True)
    RESULT.mkdir(parents=True, exist_ok=True)
    if (RESULT / "reservation.json").exists():
        raise FileExistsError("Reserved")
    rows = read(DATA / "train.json")
    assert checksum(DATA / "train.json") == read(REPORT / "reservation.json")["train"]
    for r in rows:
        if r["source"].startswith("desk-"):
            r["prompt"] = TRAIN_Q[
                int(rank("question/" + r["head"] + "/" + r["source"])[:8], 16)
                % len(TRAIN_Q)
            ]
    excluded = {
        FAMILY(r["head"])
        for r in rows + read(DATA / "test.json") + read(FOLDER / "rows.json")
    }
    for name in ("reading", "dual"):
        excluded.update(
            FAMILY(r["head"]) for r in read(PUBLIC / (name + "-sources.json"))["cases"]
        )
    for name in (
        "reference-books/formation-test.jsonl",
        "intake/reference-books.held.jsonl",
    ):
        for line in (LOCAL / name).read_text().splitlines():
            r = json.loads(line)
            excluded.update(FAMILY(h) for h in re.findall("「(.)」", r["prompt"]))
            if r.get("image"):
                excluded.add(FAMILY(r["answer"].split("。")[0]))
    desk = {
        k: v
        for f in Path("docs/glyphs/sources").glob("*.json")
        for k, v in read(f).items()
    }
    pool = {}
    for line in gzip.open(ilm_root() / "datasets/ilm_etym/zh/shuowen.jsonl.gz", "rt"):
        r = json.loads(line)
        c = r["char"]
        g = FAMILY(c)
        d = desk.get(c)
        e = edition(r)
        if (
            g in excluded
            or not e
            or not d
            or not d["forms"]
            or d["fit"] is not None
            or not d.get("shuowen")
            or d["shuowen"][0][2] != r["text"]
            or len(r["text"]) > 150
        ):
            continue
        pool.setdefault(
            g,
            dict(
                head=c,
                xu_id=r["id"],
                quote=r["text"],
                labels=[LABELS[int(i)] for i in sorted(d["forms"])],
                **e,
            ),
        )
    chosen = []
    for kind, n in [("compound", 24), ("depiction", 8)]:
        chosen.extend(
            sorted(
                (r for r in pool.values() if r["kind"] == kind),
                key=lambda r: rank("natural/" + r["head"]),
            )[:n]
        )
    if len(chosen) < 24:
        raise ValueError("Not enough fresh families")
    with sync_playwright() as p:
        tab = (
            p.chromium.connect_over_cdp("http://127.0.0.1:9478").contexts[0].new_page()
        )
        try:
            tab.goto("http://127.0.0.1:8182/glyphs/")
            tab.locator("#study").wait_for()
            for i, r in enumerate(chosen):
                r["prompt"] = TEST_Q[i % len(TEST_Q)]
                for view in ("full", "missing"):
                    d = dict(desk[r["head"]])
                    if view == "missing":
                        d.update(origin="", definition="", shuowen=[])
                    enc = tab.evaluate(
                        """async ([head,data])=>{
                        const {page}=await import('./desk.mjs');
                        return page({head,data,ink:Uint8Array.from(atob(data.ink),c=>c.charCodeAt(0))}).toDataURL().split(',')[1]
                    }""",
                        [r["head"], d],
                    )
                    r[view] = store(base64.b64decode(enc, validate=True))
        finally:
            tab.close()
    assert all(r["prompt"] not in TRAIN_Q for r in chosen)
    assert not {r["full"] for r in chosen} & {r["path"] for r in rows}
    atom(PRIVATE / "train.json", rows)
    atom(PRIVATE / "test.json", chosen)
    atom(
        RESULT / "reservation.json",
        dict(
            protocol=checksum(Path("research/formation-prompt-transfer.md")),
            parent=checksum(WEIGHT),
            train=checksum(PRIVATE / "train.json"),
            test=checksum(PRIVATE / "test.json"),
            cases=[
                dict(
                    head=r["head"],
                    kind=r["kind"],
                    image=Path(r["full"]).stem,
                    prompt=r["prompt"],
                )
                for r in chosen
            ],
        ),
    )


def compare(arm, i):
    torch.set_num_threads(1)
    torch.cuda.set_device(i)
    torch.cuda.set_per_process_memory_fraction(0.45, i)
    reservation = read(RESULT / "reservation.json")
    assert (
        checksum(PRIVATE / "test.json") == reservation["test"]
        and checksum(WEIGHT) == reservation["parent"]
    )
    assert checksum(NEW) == read(RESULT / "fit.json")["weights"]
    net = VisionChat("cuda:" + str(i), NEW if arm == "natural" else WEIGHT)
    rows = read(PRIVATE / "test.json")
    output = []

    def gen(r, view, path, source, prompt, cap):
        path = Path(path)
        assert checksum(path) == path.stem
        with Image.open(path) as pic:
            o = net.answer(prompt, pic.convert("RGB"), cap)
        output.append(
            dict(
                head=r["head"],
                source=source,
                view=view,
                image=path.stem,
                prompt=prompt,
                text=o["text"],
                stop=o["stop"],
                ids=o["ids"],
            )
        )

    for r in rows:
        group = [s for s in rows if s["kind"] == r["kind"]]
        donor = group[(group.index(r) + 1) % len(group)]
        for view, src, key in [
            ("full", r, "full"),
            ("exchanged", donor, "full"),
            ("missing", r, "missing"),
        ]:
            gen(r, view, src[key], src["head"], r["prompt"], 120)
    for r in read(FOLDER / "rows.json"):
        if r["split"] == "test":
            gen(
                r,
                "bilingual",
                FOLDER / (r["image"] + ".png"),
                r["head"],
                r["prompt"],
                160,
            )
    if arm == "natural":
        for r in read(DATA / "test.json"):
            gen(r, "canonical", r["full"], r["head"], QUESTION, 96)
    atom(RESULT / (arm + ".json"), output)


def score():
    fresh = read(PRIVATE / "test.json")
    bank = {r["head"]: r for r in fresh + read(DATA / "test.json")}
    old = {r["head"]: r for r in read(FOLDER / "rows.json") if r["split"] == "test"}
    results = {}
    details = {}
    for arm in ("natural", "parent"):
        table = {}
        for r in read(RESULT / (arm + ".json")):
            k = r["view"]
            if k == "bilingual":
                ref = old[r["head"]]
                t = normalized(r["text"])
                english = any(
                    re.search(
                        r"(?<![a-z])" + re.escape(normalized(w)) + r"(?![a-z])", t
                    )
                    for w in re.split("[;,]", ref["english"])
                    if w.strip()
                )
                g = dict(
                    english=english, joint=english and normalized(ref["chinese"]) in t
                )
            else:
                g = grade(bank[r["head"]], r)
            table.setdefault(k, {})[r["head"]] = g
        n = len(fresh)
        if (
            any(len(table[v]) != n for v in ("full", "missing", "exchanged"))
            or len(table["bilingual"]) != 24
        ):
            raise ValueError("Incomplete evaluation")
        results[arm] = {
            v: {
                f: sum(r[f] for r in group.values()) for f in next(iter(group.values()))
            }
            for v, group in table.items()
        }
        details[arm] = table
    d = np.array(
        [
            int(details["natural"]["full"][r["head"]]["joint"])
            - int(details["parent"]["full"][r["head"]]["joint"])
            for r in fresh
        ]
    )
    bounds = np.quantile(
        np.random.default_rng(61211).choice(d, (10000, len(d))).mean(axis=1),
        [0.025, 0.975],
    )
    a = results["natural"]
    qualified = bool(
        d.sum() >= 4
        and bounds[0] > 0
        and a["full"]["joint"] > a["exchanged"]["joint"]
        and a["missing"]["abstains"] * 2 >= n
        and a["bilingual"]["joint"] >= 9
        and a["bilingual"]["english"] >= 21
    )
    atom(
        RESULT / "results.json",
        dict(
            n=n,
            arms=results,
            details=details,
            weights=checksum(NEW),
            fit=checksum(RESULT / "fit.json"),
            qualified=qualified,
            replace=qualified and a["canonical"]["joint"] >= 29,
            interval=bounds.tolist(),
            wins=int(sum(d > 0)),
            losses=int(sum(d < 0)),
            expected=[
                {k: v for k, v in r.items() if k not in ("full", "missing")}
                for r in fresh
            ],
            outputs={a: checksum(RESULT / (a + ".json")) for a in details},
        ),
    )
    print(results, bounds, qualified)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "fit", "evaluate", "score"))
    action = p.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "score":
        score()
    else:
        with ExitStack() as stack:
            for path in (gpu_lock(), gpu_lock().with_name("ilm_gpu1.lock")):
                f = stack.enter_context(path.open("a"))
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for i in range(2):
                assert torch.cuda.mem_get_info(i)[0] >= 13 * 1024**3
                torch.cuda.set_per_process_memory_fraction(0.45, i)
            torch.set_num_threads(1)
            torch.manual_seed(61211)
            if action == "fit":
                from research.train_formation_views import train_registered

                train_registered(
                    PRIVATE, RESULT, WEIGHT, NEW, read(REPORT / "fit.json")["weights"]
                )
            else:
                with ProcessPoolExecutor(
                    2, mp_context=multiprocessing.get_context("spawn")
                ) as pool:
                    jobs = [
                        pool.submit(compare, a, i)
                        for i, a in enumerate(("natural", "parent"))
                    ]
                    for job in jobs:
                        job.result()
