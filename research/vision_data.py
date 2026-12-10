"""Build local, image-disjoint visual and bilingual training and evaluation manifests."""

import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from research.vision_paths import ilm_root

import pyarrow.parquet as pq
from PIL import Image

WORK = Path(".local/multimodal")
RAW = ilm_root() / "data/raw"
SEED = "equisymbol-vision-20261211/"
TRAIN_LIMITS = {"chart": 4096, "science": 3072, "translation": 4096, "dialogue_en": 2048, "dialogue_zh": 2048}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rank(s):
    return digest((SEED + s).encode())


def atom(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def collect_images(task, split, limit, banned):
    paths = sorted((WORK / task).glob(split + "-*.parquet"))
    if not paths:
        raise FileNotFoundError((task, split))
    selected = {}
    for path in paths:
        for chunk in pq.ParquetFile(path).iter_batches(batch_size=16):
            for r in chunk.to_pylist():
                if not r["image"] or not r["image"]["bytes"]:
                    continue
                data = r["image"]["bytes"]
                group = digest(data)
                if group in banned or group in selected:
                    continue
                if task == "chart":
                    prompt = r["query"] + "\nGive a short answer."
                    answer = r["label"][0]
                else:
                    options = [f"{chr(65 + i)}. {choice}" for i, choice in enumerate(r["choices"])]
                    parts = [r["hint"] or "", r["question"], *options, "Answer with the letter only."]
                    prompt = "\n".join(p for p in parts if p)
                    answer = chr(65 + r["answer"])
                selected[group] = (prompt, answer, path.name)
            # Rank whole-image groups, selecting the first original question per image.
    chosen = sorted(selected, key=rank)[:limit]
    wanted = set(chosen)
    pixel_dir = WORK / "images"
    pixel_dir.mkdir(exist_ok=True)
    missing = {g for g in wanted if not (pixel_dir / g).exists()}
    for path in paths:
        if not missing:
            break
        for chunk in pq.ParquetFile(path).iter_batches(batch_size=32, columns=["image"]):
            for r in chunk.to_pylist():
                if not r["image"]:
                    continue
                data = r["image"]["bytes"]
                g = digest(data)
                if g in missing:
                    with Image.open(io.BytesIO(data)) as im:
                        im.verify()
                    (pixel_dir / g).write_bytes(data)
                    missing.remove(g)
    assert not missing
    return [dict(task=task, group=g, image=g, prompt=selected[g][0], answer=selected[g][1],
                 source=selected[g][2]) for g in chosen]


def translations(split, limit, banned):
    # Bound the training reservoir in original corpus order; split files are official.
    path = RAW / "opus100-en-zh" / (split + ".parquet")
    selected = {}
    for b in pq.ParquetFile(path).iter_batches(batch_size=1024):
        for row in b.to_pylist():
            en, zh = (row["translation"][k].strip() for k in ("en", "zh"))
            if not 12 <= len(en) <= 350 or not 3 <= len(zh) <= 250 or not any("\u3400" <= c <= "\u9fff" for c in zh):
                continue
            g = digest((en.casefold() + "\n" + zh).encode())
            if g not in banned:
                selected.setdefault(g, (en, zh))
        if len(selected) >= max(20000, limit):
            break
    result = []
    for i, g in enumerate(sorted(selected, key=rank)[:limit]):
        en, zh = selected[g]
        prompt, answer = (("请翻译成中文。\n" + en, zh) if i % 2 == 0
                          else ("Translate into English.\n" + zh, en))
        result.append(dict(task="translation", group=g, prompt=prompt, answer=answer, source="opus100/" + split))
    return result


def dialogue(lang, blocked):
    if lang == "en":
        data = [json.loads(line) for line in (RAW / "databricks_dolly_15k/databricks-dolly-15k.jsonl").read_text().splitlines()]
        records = [(r["instruction"] + "\n" + r["context"], r["response"]) for r in data]
    else:
        data = json.loads((RAW / "alpaca_zh.json").read_bytes())
        records = [(r["instruction"] + "\n" + r["input"], r["output"]) for r in data]
    rows = {}
    for prompt, answer in records:
        prompt, answer = prompt.strip(), answer.strip()
        g = digest(" ".join(prompt.casefold().split()).encode())
        if 2 <= len(prompt) <= 1200 and 1 <= len(answer) <= 900 and g not in blocked:
            rows.setdefault(g, dict(task="dialogue_" + lang, group=g, prompt=prompt, answer=answer,
                                    source="dolly" if lang == "en" else "alpaca_zh"))
    return [rows[g] for g in sorted(rows, key=rank)]


def write_manifest(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
    temp.replace(path)
    return {"n": len(rows), "sha256": digest(path.read_bytes()), "domains": dict(Counter(r["task"] for r in rows))}


def picture_training_sentences(rows):
    from research.vision_printed_language import render
    pictures = 0
    for row in rows:
        if row["task"] != "translation" or int(rank("printed/" + row["group"])[0], 16) >= 8:
            continue
        prompt, sentence = row["prompt"].split("\n", 1)
        buffer = io.BytesIO()
        render(sentence).save(buffer, format="PNG")
        data = buffer.getvalue()
        group = digest(data)
        (WORK / "images" / group).write_bytes(data)
        row.update(image=group, prompt=prompt, source_form="printed_sentence")
        pictures += 1
    return pictures


def unique_rasters(all_sets):
    # Publisher PNG and JPEG encodings can differ despite identical image content.
    seen = set()
    for split, rows in all_sets.items():
        kept = []
        for row in rows:
            if row.get("image"):
                with Image.open(WORK / "images" / row["image"]) as im:
                    rgb = im.convert("RGB")
                    ident = digest(str(rgb.size).encode() + b"\0" + rgb.tobytes())
                if ident in seen:
                    continue
                seen.add(ident)
            kept.append(row)
        all_sets[split] = kept


def prepare():
    all_sets = {}
    blocked = set()
    dialogue_sets = {}
    for lang in ["en", "zh"]:
        rows = dialogue(lang, blocked)
        dialogue_sets[lang] = {"validation": rows[:24], "test": rows[24:48], "train": rows[48:48 + TRAIN_LIMITS["dialogue_" + lang]]}
    for split in ["validation", "test", "train"]:
        rows = []
        for task in ["chart", "science", "translation"]:
            limit = TRAIN_LIMITS[task] if split == "train" else 24
            subset = (translations(split, limit, blocked) if task == "translation"
                      else collect_images(task, "val" if task == "chart" and split == "validation" else split, limit, blocked))
            if not subset:
                raise ValueError(f"Empty {task}/{split}")
            rows.extend(subset)
            blocked.update(r["group"] for r in subset)
        for lang in ["en", "zh"]:
            rows.extend(dialogue_sets[lang][split])
        rows.sort(key=lambda r: rank("order/" + r["group"]))
        all_sets[split] = rows
    # Exclude the exact same whole prompt across folds (even if alternate upstream image encodings exist).
    held_text = {" ".join(r["prompt"].casefold().split()) for s in ("validation", "test") for r in all_sets[s]}
    all_sets["train"] = [r for r in all_sets["train"] if " ".join(r["prompt"].casefold().split()) not in held_text]
    picture_training_sentences(all_sets["train"])
    unique_rasters(all_sets)
    receipts = {s: write_manifest(WORK / (s + ".jsonl"), rows) for s, rows in all_sets.items()}
    receipts["printed_translation_training_images"] = sum(r.get("source_form")=="printed_sentence" for r in all_sets["train"])
    atom(Path("evidence/multimodal/data.json"), receipts)
    print(json.dumps(receipts), flush=True)


if __name__ == "__main__":
    prepare()
