"""Partition by original article, then construct mixed evidence about each page.

The visual language model sees the page and the question alone. The paired
training order is useful for supervision but absent at evaluation.
"""

from collections import Counter, defaultdict
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo

import pyarrow.parquet as pq

from research.open_reading import corpus as d, reserve as r
from research.visual_evidence import sources as archive
from . import study as s
from .study import c, old

TRAIN = "lessons.jsonl.gz"
CAL = "calibrate.jsonl.gz"
INPUTS = "sources.jsonl.gz"
REFERENCES = "references.jsonl.gz"
PAGES = "pages.zip"
CARD = "51dbce1e3874bc6125605e3d6865d4e8cd92e8432d763130ef74c08ceb424b8e"
TRANS = {
    "train": "c575af699c291d3dedd57b41f349836389d31f6869c47e72040f9a8f8fdae9b7",
    "validation": "c74c4f811ba6f4e40a69424e40d070bf4773e26f5a006a64993a61aae4984abc",
}
ROOT = Path.home() / ".cache/equisymbol"
PARENT = ROOT / "parallel-vacancy"


def files():
    """Use only two pinned English files, the Checklist dev member, and translations."""
    return (
        *(c.check(archive.ROOT / k, v["sha256"]) for k, v in archive.FILES.items()),
        c.check(PARENT / "original.md", CARD),
        *(c.check(translation(split), pin) for split, pin in TRANS.items()),
        *(c.check(*v["train"]) for v in d.FILES.values()),
    )


def translation(part):
    folder = PARENT if part == "train" else ROOT / s.NAME
    return folder / (part + ".parquet")


def rank(*parts):
    return c.digest("support-30270217\0" + "\0".join(map(str, parts)))


def cal_title(title):
    return int(rank("cal", title), 16) % 10 == 0


def surface(raw, text, code, group, language, tag, stats):
    p = d.clean(text)
    q = d.clean(raw["question"])
    stats["raw"] += 1
    if not d.signature(p) or not d.signature(q) or q == p:
        stats["empty_or_equal"] += 1
        return
    if len(p) + len(q) > d.CAP:
        stats["width"] += 1
        return
    if not isinstance(raw["is_impossible"], bool):
        raise ValueError("Missing answerability")
    yes = not raw["is_impossible"]
    words = []
    if yes:
        words = list(dict.fromkeys(d.clean(a["text"]) for a in raw["answers"]))
        words = [x for x in words if d.normalized(x, language)]
        if not d.all_locations(p, words):
            stats["unusable_answer"] += 1
            return
    stats["positive" if yes else "negative"] += 1
    return dict(
        uid=rank(tag, language, code),
        id=code,
        group=group,
        tag=tag,
        lang=language,
        p=p,
        q=q,
        yes=yes,
        gold=words,
    )


def bilingual(part, stats):
    assert part in ("train", "dev")
    ix = {}
    for _, title, ctx, item in archive.official("en", part):
        title = d.signature(title.replace("_", " "))
        uid = str(item["id"])
        assert title and uid not in ix
        ix[uid] = (title, ctx, item)
        row = surface(item, ctx, uid, title, "en", part, stats[part + "_en"])
        if row:
            yield row
    trans = stats[part + "_zh"]
    source = pq.ParquetFile(translation("train" if part == "train" else "validation"))
    seen = set()
    for chunk in source.iter_batches(batch_size=512, use_threads=False):
        for r0 in chunk.to_pylist():
            uid = r0["id"]
            assert uid not in seen
            seen.add(uid)
            if uid not in ix:
                trans["missing_id"] += 1
                continue
            title, ctx, item = ix[uid]
            if (
                item["question"] != r0["question_en"]
                or ctx != r0["context_en"]
                or item["is_impossible"] != r0["is_impossible"]
            ):
                trans["misaligned"] += 1
                continue
            if (
                not r0["question"]
                or not r0["context"]
                or (r0["question"], r0["context"]) == (item["question"], ctx)
            ):
                trans["untranslated"] += 1
                continue
            a = dict(r0, answers=[dict(text=x) for x in r0["answers"]["text"] if x])
            row = surface(a, r0["context"], uid, title, "zh", part, trans)
            if row:
                yield row
    trans["originals_unavailable"] += len(set(ix) - seen)


def divide(source, stats):
    fit, cal, used = [], [], set()
    for x in source:
        key = x["p"], x["q"]
        if key in used:
            stats["repeated"] += 1
            continue
        used.add(key)
        (cal if cal_title(x["group"]) else fit).append(x)
    questions = {d.signature(x["q"]) for x in fit}
    pages = {d.signature(x["p"]) for x in fit}
    eligible = defaultdict(list)
    for x in cal:
        if x["yes"]:
            if d.signature(x["q"]) in questions or d.signature(x["p"]) in pages:
                stats["reused"] += 1
            else:
                eligible[x["lang"]].append(x)
    result = []
    for lang in s.ORIGINS:
        ranked = sorted(eligible[lang], key=lambda x: rank("calibrate", x["uid"]))
        result.extend(ranked[:384])
    assert not {a["group"] for a in fit} & {a["group"] for a in result}
    return fit, result


def pair_course(fit, stats):
    page = defaultdict(lambda: {True: [], False: []})
    for row in fit:
        page[row["lang"], row["p"]][row["yes"]].append(row)
    for (lang, p), pool in page.items():
        yes, no = (
            sorted(pool[a], key=lambda x: rank("q", x["uid"])) for a in (True, False)
        )
        stat = stats["fit_" + lang]
        stat["yes"] += len(yes)
        stat["no"] += len(no)
        stat["pages"] += 1
        stat["pairs"] += min(len(yes), len(no))
        for j in range(max(len(yes), len(no))):
            items = [
                dict(uid=x[j]["uid"], q=x[j]["q"], yes=x[j]["yes"])
                for x in (yes, no)
                if j < len(x)
            ]
            yield dict(p=p, lang=lang, items=items)


class Screen:
    def __init__(self, source, previous):
        self.titles, self.pages, self.questions = set(), set(), set()
        for lang in s.ORIGINS:
            for _, title, p, qs in d.pages(lang):
                self.titles.add(title)
                self.pages.add(d.signature(p))
                self.questions.update(d.signature(a["question"]) for a in qs)
        # Include calibration text in the overlap screen too.
        for x in source:
            self.titles.add(x["group"])
            self.pages.add(d.signature(x["p"]))
            self.questions.add(d.signature(x["q"]))
        self.exact = d.Overlap((*sorted(self.pages), *sorted(self.questions)))
        self.faces = {k: d.font_chars(*f) for k, f in r.FACES.items()}
        self.old = {d.signature(x["passage"]) for x in previous}
        self.memo = {}

    def reason(self, x):
        if x["group"] in self.titles:
            return "title"
        if d.signature(x["q"]) in self.questions:
            return "question"
        if not set(x["p"] + x["q"]) <= self.faces[x["lang"]]:
            return "font"
        key = d.signature(x["p"])
        if key in self.pages:
            return "passage"
        if key in self.old:
            return "retention"
        if key not in self.memo:
            self.memo[key] = self.exact.matches(key)
        if self.memo[key]:
            return "overlap"
        return None


def best(source, screen, stats):
    grouped = defaultdict(list)
    for row in source:
        why = screen.reason(row)
        if why:
            stats["blocked_" + why] += 1
        else:
            grouped[row["p"]].append(row)
    articles = defaultdict(list)
    for p, rows in grouped.items():
        rows.sort(key=lambda x: rank("best", x["uid"]))
        choice = next(
            (
                (a, b)
                for a in rows
                if a["yes"]
                for b in rows
                if not b["yes"]
                and a["group"] == b["group"]
                and d.signature(a["q"]) != d.signature(b["q"])
            ),
            None,
        )
        if choice:
            articles[choice[0]["group"]].append(choice)
    stats.update(dict(eligible=sum(map(len, articles.values())), titles=len(articles)))
    for pages in articles.values():
        pages.sort(key=lambda ab: rank("pages", ab[0]["uid"], ab[1]["uid"]))
    order = sorted(articles, key=lambda k: rank("title", k))
    selected = []
    for i in range(max(map(len, articles.values()), default=0)):
        for group in order:
            if i < len(articles[group]):
                selected.append(articles[group][i])
                if len(selected) == 128:
                    return selected
    return selected


def external(screen, stats):
    pool = []
    for address, title, ctx, item in archive.official("zh", "dev"):
        t = d.signature(title or "") or d.signature(ctx)
        x = surface(item, ctx, str(address), t, "zh", "external", stats)
        if x:
            why = screen.reason(x)
            if why:
                stats["blocked_" + why] += 1
            else:
                pool.append(x)
    used = set()
    titles = set()
    counts = Counter()
    result = []
    for x in sorted(pool, key=lambda x: rank("dureader", x["uid"])):
        if counts[x["yes"]] == 128:
            continue
        t = d.signature(x["p"])
        if t in used or x["group"] in titles:
            continue
        used.add(t)
        titles.add(x["group"])
        counts[x["yes"]] += 1
        result.append([x])
    return result


def paint(groups, stream, inputs, refs):
    done = set()
    with ZipFile(stream, "w") as z:

        def image(text, lang):
            blob = r.print_page(text, lang)
            key = c.digest(blob)
            if key not in done:
                z.writestr(ZipInfo(key + ".png"), blob)
                done.add(key)
            return key

        for name, pages in groups.items():
            for subset in pages:
                pair = rank("pair", *(x["uid"] for x in subset))
                for item in sorted(subset, key=lambda y: rank("order", y["uid"])):
                    lang = item["lang"]
                    public = dict(
                        source=name,
                        lang=lang,
                        group=rank("article", item["group"]),
                        uid=item["uid"],
                        pair=pair,
                        p=image(item["p"], lang),
                        q=image(item["q"], lang),
                    )
                    inputs.append(public)
                    refs.append(
                        dict(
                            **public, yes=item["yes"], gold=item["gold"], pid=item["id"]
                        )
                    )
    assert len({row["uid"] for row in inputs}) == len(inputs)


def main(plan, previous):
    t, bindings = s.begin(
        "reservation",
        s.R / "sources.py",
        old.R / "corpus.py",
        old.R / "reserve.py",
        "research/visual_evidence/sources.py",
        c.check(old.path("reservation"), previous),
        *(v[0] for v in r.FACES.values()),
    )
    assert plan == s.PLAN and previous == s.PAGES
    stats = defaultdict(Counter)
    before = [c.sha(p) for p in files()]
    previous_plan = old.read("reservation", previous)
    prior = list(old.rows(previous_plan, r.PANEL))
    training = list(bilingual("train", stats))
    fit, cal = divide(training, stats["partition"])
    screen = Screen(training, prior)
    print("course", len(fit), "calibration", len(cal), flush=True)
    local = {
        TRAIN: c.rows(s.W / TRAIN, pair_course(fit, stats)),
        CAL: c.rows(s.W / CAL, cal),
    }
    dev = list(bilingual("dev", stats))
    assert not {x["uid"] for x in dev} & {x["uid"] for x in training}
    sets = {
        lang: best(
            (x for x in dev if x["lang"] == lang), screen, stats["dev_screen_" + lang]
        )
        for lang in s.ORIGINS
    }
    sets["external"] = external(screen, stats["external"])
    public, refs = [], []
    print("eligible", {k: len(v) for k, v in sets.items()}, flush=True)
    local[PAGES] = c.install(
        s.W / PAGES, lambda stream: paint(sets, stream, public, refs)
    )
    local[INPUTS] = c.rows(s.W / INPUTS, public)
    local[REFERENCES] = c.rows(s.W / REFERENCES, refs)
    assert before == [c.sha(p) for p in files()]
    summary = {}
    for name in s.SUBJECTS:
        rows = [x for x in refs if x["source"] == name]
        summary[name] = dict(
            requests=len(rows),
            pages=len(set(x["p"] for x in rows)),
            titles=len(set(x["group"] for x in rows)),
            yes=sum(x["yes"] for x in rows),
        )
    print(summary, flush=True)
    s.finish(
        "reservation",
        t,
        bindings,
        originals=before,
        files=local,
        cases=public,
        source_presplit={k: dict(v) for k, v in stats.items()},
        enrollment=summary,
        training=len(fit),
        titles=len({x["group"] for x in fit}),
        calibration=dict(Counter(x["lang"] for x in cal)),
        previous=previous,
        ignored_old=len(screen.old),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
