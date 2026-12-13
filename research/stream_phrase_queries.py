"""Read unmodified questions from development partitions. Explicit labels only here."""

from __future__ import annotations
from collections import Counter
import re
from tarfile import open as archive
from zipfile import ZipFile
import orjson
from research.vision_paths import raw_root
from research.stream_legend import ROOT, sha
from research.stream_history_pairs import h
from radial.stream_shelf import normalized

BAIDU = raw_root() / "dureader2/dureader_raw.zip"
MICROSOFT = ROOT / "materials/msmarco/queries.tar.gz"
ORIGINAL = {
    "MSMARCO": "05e4c62c9c8520cd695725340d4c990627fd1a92eb8a71b88e3c746031ba6de8",
    "DuReader": "643aa0d555b684bf3da68dc92516711223cecc899ed53f9e1ef1113dd44af571",
}
ORDER = ("zh", "en")
FORM = {
    "en": (
        r"(?:please )?define (?:the word )?{w}",
        r"(?:what(?:'s| is) (?:the )?)?(?:word )?(?:definition|meaning|etymology|origin|pronunciation|spelling|synonym|antonym)(?: of| for)? (?:the word )?{w}",
        r"what does (?:the word )?{w} mean(?: in english)?",
        r"how (?:do (?:i|you)|to) (?:pronounce|spell|define) {w}",
        r"{w} (?:meaning|definition|pronunciation|word origin|etymology|synonyms|antonyms)",
    ),
    "zh": (
        r"(?:请问[， ]?)?{w}(?:是什么意[思义]|什么意思|是什么意思啊|的意思(?:是(?:什么|啥))?|是啥意思|的含义|的意思是什么呢)",
        r"(?:请问[， ]?)?{w}(?:这个字|一字|字)?(?:怎么读|怎么念|念什么|的读音|的拼音|的部首|怎么写|的笔顺|的繁体字|的近义词|的反义词)",
        r"(?:请问[， ]?)?(?:英语|英文|单词) ?{w}(?:是什么意思|怎么读|的意思|的汉语意思|什么意思|翻译成中文)",
        r"{w}(?:的英文|的英语|英文怎么说|英语怎么说|用英语怎么说|用英文怎么说)",
    ),
}
UNIT = {"en": r"([a-z]{3,24})", "zh": r"([a-z]{2,24}|[\u3400-\u9fff]{1,4})"}
REG = {
    z: [
        re.compile(
            r"\s*" + p.format(w=r"""[“‘\"']?""" + UNIT[z] + r"""[”’\"']?""") + r"[？?。!！]?\s*",
            re.I | re.ASCII,
        )
        for p in pats
    ]
    for z, pats in FORM.items()
}


def literal(z, s):
    if not s.isprintable() or len(s) > 128:
        return
    # Reject ambiguous boundaries, even when both words occur in the index.
    spans = {}
    for i, rx in enumerate(REG[z]):
        m = rx.fullmatch(s)
        if m:
            spans.setdefault(m.span(1), i)
    if len(spans) == 1:
        (start, end), rule = next(iter(spans.items()))
        return s[start:end], start, rule


def records(lang):
    if lang == "zh":
        assert sha(BAIDU) == ORIGINAL["DuReader"]
        with ZipFile(BAIDU) as z:
            for tag in ("search", "zhidao"):
                with z.open("raw/devset/" + tag + ".dev.json") as f:
                    for i, row in enumerate(f):
                        item = orjson.loads(row)
                        yield tag, i, str(item["question_id"]), item["question"]
    elif lang == "en":
        assert sha(MICROSOFT) == ORIGINAL["MSMARCO"]
        with archive(MICROSOFT, "r:gz") as f:
            for i, row in enumerate(f.extractfile("queries.dev.tsv")):
                qid, query = row.decode("utf-8").rstrip("\r\n").split("\t", 1)
                yield "msmarco", i, qid, query
    else:
        raise ValueError("Unknown dev file")


def questions(shelf, blocked, held):
    used = set()
    info = {}
    selected = []
    for z in ORDER:
        counters = Counter()
        best = {}
        for tag, i, qid, query in records(z):
            counters[tag + "_seen"] += 1
            hit = literal(z, query)
            if not hit:
                continue
            counters["single_word"] += 1
            w, start, rule = hit
            page = shelf.lookup(w)
            if not page:
                continue
            counters["in_catalogue"] += 1
            if page.group in used or h(query) in held or page.group in blocked:
                counters["omitted_previous"] += 1
                continue
            counters["eligible"] += 1
            rank = h("readers-v1/" + z + "/" + normalized(w) + "/" + tag + "/" + qid)
            item = dict(
                origin=tag,
                id=qid,
                index=i,
                lang=z,
                word=w,
                script="latin" if w.isascii() else "han",
                group=page.group,
                query=query,
                start=start,
                rule=rule,
                rank=rank,
                title=page.head,
                entry=h(page.text()),
            )
            if page.group not in best or rank < best[page.group]["rank"]:
                best[page.group] = item
        sample = sorted(best.values(), key=lambda x: x["rank"])[:128]
        selected.extend(sample)
        used.update(x["group"] for x in sample)
        info[z] = dict(
            counters,
            families=len(best),
            retained=len(sample),
            scripts=Counter(x["script"] for x in sample),
            origins=Counter(x["origin"] for x in sample),
        )
    return selected, info
