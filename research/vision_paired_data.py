"""Reserve two distinct source-verified facts per pictured article in both Chinese scripts."""
from itertools import combinations
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

from research.chat_assets import checksum
from research.vision_data import WORK, atom, digest, rank
from research.vision_grounded_data import CMRC, load, normalize, rows, store_image
from research.vision_paths import ilm_root

PUBLIC = Path("evidence/multimodal/paired-reading")
PRIVATE = WORK / "paired-reading"
MODEL = Path("models/vision-chat/controls/paired-reading.safetensors")
ROUTER = MODEL.with_suffix(".json")
FILES = {"cmrc": ("cmrc2018/cmrc2018_train.json", "cmrc2018/cmrc2018_dev.json"),
         "drcd": ("drcd/DRCD_training.json", "drcd/DRCD_dev.json")}


def run():
    raw = ilm_root() / "data/raw"
    spec = spec_from_file_location("protected_reservation", ilm_root() / "scripts/span_reservation.py")
    guard = module_from_spec(spec)
    spec.loader.exec_module(guard)
    reservation = guard.Reservation()
    norm = guard.normalized
    taken_titles, taken_passages, taken_questions = set(), set(), set()
    old_groups = set()
    for path in (WORK / "intake").glob("*.held.jsonl"):
        if path.name == "paired-reading.held.jsonl":
            continue
        for row in rows(path):
            taken_questions.add(norm(row["prompt"].removeprefix(CMRC)))
            old_groups.add(row["group"])
    for lang in ("zh", "en"):
        for article in load(raw / "xquad" / f"xquad.{lang}.json")["data"]:
            taken_titles.add(norm(article["title"]))
            taken_passages.update(norm(p["context"]) for p in article["paragraphs"])
    for path, field in (("grounded-pages/preparation.json", "articles"), ("grounded-pages/natural-sources.json", "cases"),
                        ("page-evidence/reservation.json", "cases"), ("page-utility/reservation.json", "cases")):
        old_groups.update(r["group"] for r in load(PUBLIC.parent / path)[field])
    output = {"test": [], "calibration": [], "train": []}

    def take(corpus, split, limit):
        articles = load(raw / FILES[corpus][int(split == "test")])["data"]
        selected = []
        for article in sorted(articles, key=lambda a: rank("paired-reading/title/" + norm(a["title"]))):
            title = norm(article["title"])
            legacy = normalize(article["title"])
            if title in taken_titles or any(digest((prefix + legacy).encode()) in old_groups for prefix in ("cmrc/", "declared-family/cmrc/")):
                continue
            if corpus == "drcd" and title in reservation.titles:
                continue
            for para in sorted(article["paragraphs"], key=lambda p: rank("paired-reading/para/" + p["id"])):
                passage = para["context"]
                if not 100 <= len(passage) <= 520 or norm(passage) in taken_passages:
                    continue
                if corpus == "drcd" and (para["id"] in reservation.by_paragraph or reservation.overlaps(passage)):
                    continue
                questions = []
                for q in sorted(para["qas"], key=lambda q: rank("paired-reading/q/" + q["id"])):
                    if norm(q["question"]) in taken_questions or q["id"] in reservation.by_question:
                        continue
                    ans = list(dict.fromkeys(a["text"] for a in q["answers"] if a["text"] and
                        passage[a["answer_start"]:a["answer_start"] + len(a["text"])] == a["text"]))
                    if ans and all(1 <= len(a) <= 28 and norm(a) for a in ans):
                        questions.append(dict(id=q["id"], prompt=q["question"], answers=ans))
                pair = next(((a,b) for a,b in combinations(questions, 2) if norm(a["prompt"]) != norm(b["prompt"])
                    and all(norm(x) not in norm(y) and norm(y) not in norm(x) for x in a["answers"] for y in b["answers"])), None)
                if pair:
                    selected.append(dict(group=digest(("paired-reading/" + title).encode()), corpus=corpus,
                        paragraph=para["id"], context=passage, image=store_image(passage), questions=list(pair)))
                    taken_titles.add(title)
                    taken_passages.add(norm(passage))
                    taken_questions.update(norm(q["prompt"]) for q in pair)
                    break
            if len(selected) == limit:
                break
        if split != "train" and len(selected) != limit:
            raise ValueError(f"Insufficient {corpus} {split} articles: {len(selected)}")
        print(corpus, split, len(selected), flush=True)
        for i, row in enumerate(selected):
            answers = [norm(a) for q in row["questions"] for a in q["answers"]]
            candidates = (selected[(i+j) % len(selected)] for j in range(1,len(selected)))
            other = next(s for s in candidates if all(a not in norm(s["context"]) for a in answers))
            row["donor"] = other["image"]
        for row in selected:
            del row["context"]
        output[split].extend(selected)

    for corpus in FILES:
        take(corpus, "test", 32)
    for paths in FILES.values():
        for a in load(raw / paths[1])["data"]:
            taken_titles.add(norm(a["title"]))
            taken_passages.update(norm(p["context"]) for p in a["paragraphs"])
            taken_questions.update(norm(q["question"]) for p in a["paragraphs"] for q in p["qas"])
    for split, limit in (("calibration", 48), ("train", 768)):
        for corpus in FILES:
            take(corpus, split, limit)
    for key in ("group","image"):
        values = [r[key] for v in output.values() for r in v]
        if len(set(values)) != len(values):
            raise ValueError("Source collision across families")
    for name, part in output.items():
        atom(PRIVATE / (name + ".json"), part)
    atom(PUBLIC / "reservation.json", dict(protocol=checksum(Path("research/vision-paired-reading.md")),
        previous=checksum(Path("models/vision-chat/page-evidence.json")), sources={f:checksum(raw/f) for pair in FILES.values() for f in pair},
        files={k:checksum(PRIVATE/(k+".json")) for k in output}, articles={k:len(v) for k,v in output.items()},
        cases=[dict(group=r["group"],corpus=r["corpus"],image=r["image"],donor=r["donor"],
                    questions=[q["id"] for q in r["questions"]]) for r in output["test"]]))


if __name__ == "__main__":
    run()
