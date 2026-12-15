"""Measure the missing long labels in complete original question/paragraph pairs."""

from collections import Counter
from pathlib import Path
from time import perf_counter
from research.vision_paths import ilm_root
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

ROOT = Path("evidence/stream-v1/page-encoder/extent-free/reopen/")
PRIVATE = Path(".local/stream-v1/page-encoder/extent-free/reopen/")
PLAN = "b7041be42463f277949633d0891673dc2f6b0feb5338484b0f59d1f00711bfef"
SOURCES = {
    "en_train": (
        ".local/squad/train-v1.1.json",
        "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955",
    ),
    "en_dev": (
        ".local/squad/dev-v1.1.json",
        "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9",
    ),
    "zh_train": (
        "cmrc2018_train.json",
        "5497aa2f81908e31d6b0e27d99b1f90ab63a8f58fa92fffe5d17cf62eba0c212",
    ),
    "zh_dev": ("cmrc2018_dev.json", "e9ff74231f05c230c6fa88b84441ee334d97234cbb610991cd94b82db00c7f1f"),
}


def books(name):
    src, pin = SOURCES[name]
    file = Path(src) if name.startswith("en") else ilm_root() / "data/raw/cmrc2018" / src
    assert sha(file) == pin
    return read(file)["data"]


def resolve(page, qa):
    ref = qa.get("answers", [])
    if not ref or any(not a.get("text") for a in ref):
        return "empty", ()
    matches = set()
    for label in ref:
        text = label["text"]
        left = label["answer_start"]
        if not isinstance(left, int) or left < 0 or page[left : left + len(text)] != text:
            return "malformed", ()
        matches.add((left, left + len(text)))
    sizes = [b - a for a, b in matches]
    kind = "long" if min(sizes) > 96 else ("short" if max(sizes) <= 96 else "mixed")
    return kind, tuple(sorted(matches))


def count(dataset):
    counts = Counter()
    mixed_titles = set()
    mixed_pages = set()
    for doc in books(dataset):
        counts["documents"] += 1
        for entry in doc["paragraphs"]:
            counts["pages"] += 1
            p = entry["context"]
            ok = Counter()
            for qa in entry["qas"]:
                counts["all"] += 1
                k, spans = resolve(p, qa)
                counts[k] += 1
                counts["long_intervals"] += sum(b - a > 96 for a, b in spans)
                if k in ("empty", "malformed"):
                    continue
                if not qa["question"] or len(p) + len(qa["question"]) > 960:
                    continue
                counts["fit_" + k] += 1
                counts["fit_long_intervals"] += sum(b - a > 96 for a, b in spans)
                ok[k] += 1
            if ok["long"] and ok["short"]:
                mixed_titles.add(doc["title"])
                mixed_pages.add(p)
                counts["paired_pages"] += 1
                counts["long_with_short"] += ok["long"]
                counts["short_with_long"] += ok["short"]
    return dict(**counts, distinct_paired_pages=len(mixed_pages), titles_with_pairs=len(mixed_titles))


def main():
    start = perf_counter()
    cg = cpu()
    file = ROOT / "census.json"
    assert __debug__ and not file.exists() and sha(ROOT / "census.md") == PLAN
    totals = {k: count(k) for k in SOURCES}
    ok = {
        lang: totals[lang + "_train"]["distinct_paired_pages"] >= 512
        and totals[lang + "_dev"]["distinct_paired_pages"] >= 24
        for lang in ("en", "zh")
    }
    write(
        file,
        dict(
            plan=PLAN,
            sources={k: v[1] for k, v in SOURCES.items()},
            code=sha(Path(__file__)),
            counts=totals,
            eligible=ok,
            cost=receipt(cg, start),
        ),
    )
    print(sha(file), ok)


if __name__ == "__main__":
    main()
