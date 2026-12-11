"""Train and compare a source-grounded bilingual entry reader on disjoint glyph families."""

import argparse
import base64
import fcntl
import hashlib
import json
import re
import time
import unicodedata
from pathlib import Path

from PIL import Image
import torch

from radial.vision_batch import backward_batch
from radial.vision_chat import PROMOTED, VisionChat
from radial.vision_evidence_serving import configuration, restore
from research.chat_assets import checksum
from research.historical_glyph_data import WORK, PUBLIC
from research.vision_data import atom
from research.vision_energy import cumulative, snapshot
from research.vision_paths import gpu_lock

FOLDER = WORK / "bilingual"
REPORT = PUBLIC / "bilingual"
WEIGHTS = Path("models/vision-chat/controls/historical-bilingual.safetensors")
QUESTIONS = (
    "请读这张资料页，写出《说文解字》的原文，并给出这个字的英文释义。",
    "这个字在《说文》里怎么说？请引原文，再用英文说明字义。",
    "抄录资料中的古文字书释文，然后写出所列的英语译义。",
    "Read the pictured entry. Give the original Shuowen wording and its English gloss.",
)
TEST_QUESTION = "请看图。我要两项内容：许慎的完整释文，以及这个汉字的英文译词。"


def read(path):
    return json.loads(path.read_bytes())


def rank(char):
    return hashlib.sha256(("history-bilingual-v1/" + char).encode()).digest()


def prepare():
    from playwright.sync_api import sync_playwright

    if (REPORT / "reservation.json").exists():
        raise FileExistsError("The bilingual roster is already frozen.")
    FOLDER.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    data = {
        c: d
        for path in sorted(Path("docs/glyphs/sources").glob("*.json"))
        for c, d in read(path).items()
        if d.get("shuowen") and d.get("definition") and len(d["forms"]) >= 2
    }

    def target(c):
        return data[c]["shuowen"][0][2] + "\n" + data[c]["definition"]

    train = sorted((c for c in data if data[c]["fit"] is True), key=rank)
    targets = {target(c) for c in train}
    previous = {
        r["head"]
        for name in ("reading", "dual")
        for r in read(PUBLIC / (name + "-sources.json"))["cases"]
    }
    test = sorted(
        (
            c
            for c in data
            if data[c]["fit"] is False
            and c not in previous
            and data[c]
            .get("origin", "")
            .startswith(("Pictogram", "Ideogram", "Compound", "Phono-semantic"))
            and target(c) not in targets
        ),
        key=rank,
    )[:24]
    assert len(test) == 24 and not set(train) & set(test)
    rows = []
    with sync_playwright() as pool:
        browser = pool.chromium.connect_over_cdp("http://127.0.0.1:9478")
        tab = browser.contexts[0].new_page()
        try:
            tab.goto("http://127.0.0.1:8182/glyphs/")
            tab.locator("#study").wait_for()
            for split, chars in (("train", train), ("test", test)):
                for i, c in enumerate(chars):
                    d = data[c]
                    png = base64.b64decode(
                        tab.evaluate(
                            """async ([head,data])=>{
                        const {page}=await import('./desk.mjs');
                        const ink=Uint8Array.from(atob(data.ink),c=>c.charCodeAt(0));
                        return page({head,data,ink}).toDataURL('image/png').split(',')[1]
                    }""",
                            [c, d],
                        ),
                        validate=True,
                    )
                    digest = hashlib.sha256(png).hexdigest()
                    (FOLDER / (digest + ".png")).write_bytes(png)
                    q = (
                        TEST_QUESTION
                        if split == "test" and i % 4 == 0
                        else QUESTIONS[i % 4]
                    )
                    rows.append(
                        dict(
                            split=split,
                            head=c,
                            image=digest,
                            prompt=q,
                            chinese=d["shuowen"][0][2],
                            english=d["definition"],
                            answer=target(c),
                        )
                    )
        finally:
            tab.close()
    path = FOLDER / "rows.json"
    atom(path, rows)
    atom(
        REPORT / "reservation.json",
        dict(
            train=train,
            test=test,
            rows=checksum(path),
            protocol=checksum(Path("research/historical-bilingual-reading.md")),
            parent=checksum(PROMOTED),
            desk=checksum(Path("docs/glyphs/desk.mjs")),
            source=checksum(Path("docs/glyphs/release.json")),
        ),
    )
    print("Reserved", len(train), len(test), flush=True)


def image(row):
    path = FOLDER / (row["image"] + ".png")
    if checksum(path) != row["image"]:
        raise ValueError("Source page changed")
    with Image.open(path) as im:
        return im.convert("RGB")


def fit(rows):
    if WEIGHTS.exists() or (REPORT / "fit.json").exists():
        raise FileExistsError("Existing fit")
    torch.manual_seed(20261211)
    chat = VisionChat("cuda", PROMOTED)
    params = list(chat.trainable().values())
    opt = torch.optim.AdamW(params, lr=4e-5, weight_decay=0.01)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    board = snapshot()
    count = 0
    for offset in range(0, len(rows), 4):
        batch = rows[offset : offset + 4]
        opt.zero_grad(set_to_none=True)
        _, used, tokens = backward_batch(chat, batch, image)
        if used != len(batch):
            raise ValueError("Training page exceeds context")
        count += tokens
        for p in params:
            if p.grad is not None:
                p.grad.div_(used)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 4e-5 * min(1.0, (offset // 4 + 1) / 24)
        opt.step()
        if (
            time.monotonic() - start > 1200
            or torch.cuda.max_memory_allocated() > 20 * 1024**3
        ):
            raise RuntimeError("Resource budget exceeded")
        if offset % 200 == 0:
            print("fit", offset + used, len(rows), flush=True)
    torch.cuda.synchronize()
    chat.save(WEIGHTS)
    atom(
        REPORT / "fit.json",
        dict(
            weights=checksum(WEIGHTS),
            parent=checksum(PROMOTED),
            registration=checksum(REPORT / "reservation.json"),
            steps=(len(rows) + 3) // 4,
            rows=len(rows),
            tokens=count,
            trainable=sum(p.numel() for p in params),
            gpu=torch.cuda.get_device_name(),
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
            board_millijoules=cumulative(0, board),
        ),
    )


def compare(rows):
    results = []
    for arm in ("released", "fitted"):
        if arm == "released":
            model = restore("cuda", PROMOTED, configuration(checksum(PROMOTED)))
        else:
            if checksum(WEIGHTS) != read(REPORT / "fit.json")["weights"]:
                raise ValueError("Reader weights changed")
            model = VisionChat("cuda", WEIGHTS)
        for i, row in enumerate(rows):
            for condition in ("matched", "exchanged"):
                src = row if condition == "matched" else rows[(i + 1) % len(rows)]
                out = model.answer(row["prompt"], image(src), 160)
                results.append(
                    dict(
                        head=row["head"],
                        source=src["image"],
                        arm=arm,
                        condition=condition,
                        prompt=row["prompt"],
                        text=out["text"],
                        ids=out["ids"],
                        stop=out["stop"],
                    )
                )
        del model
        torch.cuda.empty_cache()
        print("compared", arm, flush=True)
    atom(REPORT / "outputs.json", results)


def normalized(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip().casefold()


def score(rows):
    bank = {r["head"]: r for r in rows}
    scores = {}
    answers = []
    for out in read(REPORT / "outputs.json"):
        row = bank[out["head"]]
        text = normalized(out["text"])
        english = [normalized(w) for w in re.split("[;,]", row["english"]) if w.strip()]
        en = any(
            re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", text)
            for w in english
        )
        zh = normalized(row["chinese"]) in text
        scores.setdefault(out["arm"], {}).setdefault(out["condition"], []).append(
            (en, zh, en and zh)
        )
        answers.append(
            dict(
                head=row["head"],
                arm=out["arm"],
                condition=out["condition"],
                english=en,
                chinese=zh,
                both=en and zh,
            )
        )
    totals = {
        a: {
            c: dict(zip(("english", "chinese", "both"), map(sum, zip(*v))))
            for c, v in cond.items()
        }
        for a, cond in scores.items()
    }
    n = totals["fitted"]["matched"]["both"]
    train = [r for r in read(FOLDER / "rows.json") if r["split"] == "train"]
    overlap = {
        k: sum(r[k] in {t[k] for t in train} for r in rows)
        for k in ("english", "chinese", "answer")
    }
    atom(
        REPORT / "result.json",
        dict(
            totals=totals,
            n=len(rows),
            overlap=overlap,
            grades=answers,
            weights=read(REPORT / "fit.json")["weights"],
            fit_sha256=checksum(REPORT / "fit.json"),
            accepted=n >= 4 + totals["released"]["matched"]["both"]
            and n > totals["fitted"]["exchanged"]["both"],
            outputs=checksum(REPORT / "outputs.json"),
        ),
    )
    print(totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "fit", "compare", "score"))
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    else:
        receipt = read(REPORT / "reservation.json")
        if (
            checksum(FOLDER / "rows.json") != receipt["rows"]
            or checksum(PROMOTED) != receipt["parent"]
        ):
            raise ValueError("Roster or parent changed")
        rows = [
            r
            for r in read(FOLDER / "rows.json")
            if r["split"] == ("train" if action == "fit" else "test")
        ]
        if action == "score":
            score(rows)
        else:
            with gpu_lock().open("a") as guard:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                assert torch.cuda.device_count() == 1
                torch.set_num_threads(2)
                {"fit": fit, "compare": compare}[action](rows)
