"""Select unseen QA articles. Discard key fields before examining eligibility."""

from collections import Counter, defaultdict
from pathlib import Path
import sys

from research.visual_dialogue import common as c
from research.ink_prediction import study as ink
from research.question_contrast import study as mt
from . import study as s


TEN = Path("evidence/tenfold/external-reservation.json")
RESERVE = "1b0e48d1087733b1e4b315e72f884909b4b156180105adb2a550f848583f59ac"
SECOND = "5a677edf5f2d985e336dac46251f7405658555db91a97ab4ad594525b42a3bec"
SMALL = [
    Path("evidence/compact-general") / (name + "-reading.json")
    for name in ["parent", "student", "teacher", "qwen"]
]
SOURCE = c.E / "training.json"


def past():
    reservation = c.read(TEN, RESERVE)
    assert reservation["revision"] == s.REV
    previous = {u for u, n in reservation["cases"]}
    assert len(previous) == 128
    c.check(SMALL[0], SECOND)
    compact = [{row["url"] for row in c.read(p)["answers"]} for p in SMALL]
    assert all(len(x) == 64 and x == compact[0] for x in compact)
    return previous, compact[0]


def read_material(lang):
    path, digest = s.SOURCES[lang]
    seen = defaultdict(dict)
    with c.check(path, digest).open("rb") as lines:
        for raw in lines:
            d = c.orjson.loads(raw)
            del d["correct_answer_num"]
            assert d["dialect"] == lang
            target = seen[d["link"]]
            q = d["question_number"]
            if q in target:
                raise ValueError("Duplicate number")
            target[q] = dict(
                n=q,
                page=d["flores_passage"],
                ask=d["question"],
                options=[d[f"mc_answer{i}"] for i in range(1, 5)],
            )
    assert sum(map(len, seen.values())) == 900
    return dict(seen)


def exclusions(data_pin):
    training = c.read(SOURCE, ink.TRAIN)
    words = set()
    n = 0
    for row in c.consume(c.W / "training.jsonl.gz", training["training"]):
        for key in ("page", "question", "answer"):
            txt = row.get(key)
            if isinstance(txt, str) and txt.strip():
                words.add(c.identity(txt))
        n += 1
    assert n == 32768
    contrast = mt.read("data", data_pin)
    name = "lessons.jsonl.gz"
    other = {
        q["sha"]
        for p in c.consume(mt.FOLDER / name, contrast["files"][name])
        for q in p["examples"]
    }
    return words, other


def reason(mats, words, contrast):
    if any(len(v) != 2 for v in mats) or any(v.keys() != mats[0].keys() for v in mats):
        return "different_or_single_question"
    for lang in mats:
        a, b = lang.values()
        if a["page"] != b["page"]:
            return "different_paragraphs"
        if c.identity(a["ask"]) == c.identity(b["ask"]):
            return "repeated_question"
        for q in lang.values():
            if not all(t.strip() for t in [q["page"], q["ask"], *q["options"]]):
                return "blank"
            if c.identity(q["ask"]) in words or c.identity(q["page"]) in words:
                return "old_course"
            if c.digest(q["ask"]) in contrast:
                return "new_course"
    return None


def main(data_pin):
    start = s.begin("selection")
    controls = past()
    excluded = set.union(*controls)
    words, extra = exclusions(data_pin)
    material = [read_material(lang) for lang in s.LANG]
    links = set.union(*(set(m) for m in material))
    eligible = []
    counts = Counter()
    for link in sorted(links):
        issue = (
            "previous_article"
            if link in excluded
            else reason([m.get(link, {}) for m in material], words, extra)
        )
        if issue is None:
            eligible.append((c.digest("parallel-pages/1200473/" + link), link))
        else:
            counts[issue] += 1
    chosen = sorted(eligible)[:96]
    public = []
    private = []
    for ordinal, (rank, link) in enumerate(chosen):
        assert c.digest(link) not in {r["article"] for r in public}
        for lang, m in zip(s.LANG, material, strict=True):
            a, b = [m[link][n] for n in sorted(m[link])]
            address = dict(
                article=c.digest(link),
                rank=rank,
                lang=lang,
                ordinal=ordinal,
                page_sha=c.digest(a["page"]),
                numbers=[a["n"], b["n"]],
                questions=[c.digest(x["ask"]) for x in (a, b)],
                options=[[c.digest(t) for t in x["options"]] for x in (a, b)],
            )
            public.append(address)
            private.append(
                address
                | dict(
                    link=link,
                    page=a["page"],
                    items=[{k: v for k, v in x.items() if k != "page"} for x in (a, b)],
                )
            )
    sha = c.rows(s.ROSTER, private)
    scope = s.bind(s.R / "selection.py", TEN, *SMALL, SOURCE, mt.path("data"))
    s.publish(
        "selection",
        start,
        scope,
        links=len(links),
        earlier=list(map(len, controls)),
        prior_union=len(excluded),
        excluded=counts,
        eligible=len(eligible),
        selected=len(chosen),
        approved=len(chosen) >= 48,
        revision=s.REV,
        inputs={k: v[1] for k, v in s.SOURCES.items()},
        course=ink.TRAIN,
        other=data_pin,
        private=sha,
        roster=public,
    )
    print(counts, len(eligible), len(chosen), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
