"""Use the publisher's entire section. Disjoint answer and input ledgers."""

from collections import Counter, defaultdict
import csv
import hashlib
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from research.vision_paths import ilm_root
from research.turn_memory import census, course
from . import study as s
from .study import c, tm

ARCHIVE = "353ec962a911ea9b2a4fbba2fe9fdebe2a92c392ce4be36194f2062f0ac9a998"
HISTORIC = "61db1c4436ec60ac46051fd0e077ab95b77f38221f0fcca318f00a6e13a0a077"
OPTICAL = "503df7f776d95fac1e5d45b219e9a946fb5989a1474797e3f9e90206ebe16f2b"
INPUT = "sources/input.jsonl.gz"
FABLE = "sources/train.jsonl.gz"
QA = "sources/coqa.jsonl.gz"


def normalize(txt):
    return " ".join((txt or "").split())


def runs(txt):
    source = "".join(x for x in txt.casefold() if x.isalnum())
    return (source[i : i + 47] for i in range(len(source) - 46))


def earlier(origin, pin, n):
    data = [v for v in c.read(origin, pin) if v["task"] == "stories"]
    assert len(data) == n and len(set(x["family"] for x in data)) == n // 2
    keys = {x["source_id"]: normalize(x["q"]) for x in data}
    assert len(keys) == n
    return keys


def contents(archive, excluded, older):
    reserved = {key.rsplit("/", 1)[0] for key in excluded}
    assert len(reserved) == 48
    summary = defaultdict(Counter)
    train = []
    questions = []
    answers = []
    seen = set()
    section_cache = {}
    titles = set()
    with ZipFile(c.check(archive, ARCHIVE)) as z:

        def read(name):
            return csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig")))

        names = sorted(
            name
            for name in z.namelist()
            if "/data-by-train-split/questions/" in name
            and name.endswith("-questions.csv")
        )
        for name in names:
            split = name.split("/")[-2]
            title = Path(name).name.removesuffix("-questions.csv")
            assert split in ("train", "val", "test") and title not in titles
            titles.add(title)
            group = "earlier" if title in reserved else split
            assert group != "earlier" or split == "train"
            log = summary[group]
            log["stories"] += 1
            full = name.replace("/questions/", "/section-stories/").replace(
                "-questions.csv", "-story.csv"
            )
            sections = {row["section"]: normalize(row["text"]) for row in read(full)}
            for row in read(name):
                rawid = title + "/" + row["question_id"]
                log["rows"] += 1
                if row["local-or-sum"] != "local":
                    log["summary"] += 1
                    continue
                item = row["cor_section"]
                p = sections.get(item, "")
                q = normalize(row["question"])
                refs = list(
                    dict.fromkeys(
                        x
                        for j in range(1, 7)
                        if (x := normalize(row.get("answer" + str(j))))
                    )
                )
                if not p or not q or not refs:
                    log["empty_or_missing_section"] += 1
                    continue
                if group == "earlier" and rawid not in excluded:
                    log["other"] += 1
                    continue
                if rawid in excluded or rawid in older:
                    old = (excluded if rawid in excluded else older)[rawid]
                    assert q == old
                    assert (rawid in excluded) == (group == "earlier")
                    assert rawid not in seen
                    seen.add(rawid)
                source = dict(
                    id=rawid,
                    group=group,
                    title=title,
                    section=item,
                    question=q,
                    passage=p,
                    prior=rawid in seen,
                )
                log["local"] += 1
                if group == "train":
                    train.append(source | dict(answer=refs[0]))
                else:
                    log["prior"] += int(source["prior"])
                    log["over_input_limit"] += int(len(p) > 4096 or len(q) > 256)
                    identity = (title, item)
                    assert section_cache.setdefault(identity, p) == p
                    questions.append(source | dict(ordinal=len(questions)))
                    answers.append(dict(id=rawid, answers=refs))
    assert seen == set(excluded) | set(older)
    assert len(titles) == 278 and summary["earlier"]["local"] == 96
    assert all(summary[k]["stories"] == 23 for k in ("val", "test"))
    assert len(questions) == len({r["id"] for r in questions})
    first = {}
    for x in questions:
        first.setdefault((x["group"], x["title"]), x)
    for x in questions:
        group = x["group"]
        names = [k for k in first if k[0] == group]
        j = names.index((group, x["title"]))
        other = first[names[(j + 1) % len(names)]]
        assert x["title"] != other["title"] and x["passage"] != other["passage"]
        x["donor"] = other["ordinal"]
    return train, questions, answers, summary


class Screen:
    def __init__(self, held):
        self.keys = {r[k].casefold() for r in held for k in ("question", "passage")}
        self.runs = set(v for p in self.keys for v in runs(p))
        self.checked = {}

    def reject(self, p, q, target, log, original=None):
        if not 1 <= len(p) <= 4096 or not 1 <= len(q) <= 256:
            log["input_size"] += 1
            return True
        if not 1 <= len(target) <= s.MAXIMUM:
            log["answer_size"] += 1
            return True
        if any(
            t is not None and normalize(t).casefold() in self.keys
            for t in (p, q, original)
        ):
            log["collision"] += 1
            return True
        if p not in self.checked:
            self.checked[p] = not self.runs.isdisjoint(runs(p))
            log["passages_with_shared_run"] += int(self.checked[p])
        log["shared_run"] += int(self.checked[p] or not self.runs.isdisjoint(runs(q)))
        log["retained"] += 1
        return False


def coqa(screen, log):
    src = tm.read("census", course.LOCK)
    record = tm.read("course", s.TRAIN)
    h = hashlib.sha256()
    out = []
    k = 0
    for story in tm.rows(src, census.FIT):
        p = census.ink(story["story"])
        prev = ""
        for i, (query, reply) in enumerate(
            zip(story["questions"], story["answers"], strict=True)
        ):
            q = census.ink(query["input_text"])
            combined = prev + " " + q if prev and len(prev) + len(q) < census.ASK else q
            prev = q
            target = normalize(reply["input_text"])
            ident = tm.key(story["id"], i)
            h.update(ident.encode())
            log["rows"] += 1
            if not screen.reject(p, combined, target, log, q):
                out.append(
                    dict(
                        index=k,
                        answer=target,
                        id=ident,
                        marks=len(q),
                        context=len(combined),
                        page=len(p),
                    )
                )
            k += 1
    assert k == 107434 and h.hexdigest() == record["order"]
    return out


def main(pin):
    assert pin == s.PLAN
    parent = ilm_root()
    data = parent / "data/raw/fairytaleqa/a24ddc1.zip"
    prior = parent / "artifacts/story_answer_fit_v1/confirmation.json"
    pair = parent / "artifacts/optical_competition_v1/confirmation.json"
    start = s.start(
        "source",
        s.R / "reserve.py",
        tm.R / "census.py",
        tm.R / "course.py",
        tm.path("census"),
        "research/vision_paths.py",
    )
    training, items, answers, summary = contents(
        data, earlier(prior, HISTORIC, 96), earlier(pair, OPTICAL, 92)
    )
    check = Screen(items)
    valid = [
        r
        for r in training
        if not check.reject(r["passage"], r["question"], r["answer"], summary["train"])
    ]
    targets = coqa(check, summary["CoQA"])
    assert len(valid) > 3000 and len(targets) > 100000
    assert {x["title"] for x in valid}.isdisjoint(x["title"] for x in items)
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp) / "sources"
        root.mkdir()
        files = {
            k: c.rows(root / Path(k).name, vals)
            for k, vals in [
                (INPUT, items),
                (FABLE, valid),
                (QA, targets),
                (s.SECRET, answers),
            ]
        }
        assert not (s.W / "sources").exists()
        root.rename(s.W / "sources")
    print({k: dict(v) for k, v in summary.items()}, flush=True)
    s.finish(
        "source",
        start,
        files=files,
        stats=summary,
        inputs=len(items),
        archive=ARCHIVE,
        questions=sum(len(v["question"]) for v in items),
        earlier=HISTORIC,
        optical=OPTICAL,
        data=course.LOCK,
        course=s.TRAIN,
        development=s.GROUPS,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
