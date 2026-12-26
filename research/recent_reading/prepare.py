"""Keep article openings and screen the common adaptation course before any answers."""

from collections import Counter
import html
import re
import unicodedata as ud
from research.ink_prediction import study as teacher
from equisymbol.visual_dialogue import ink
from . import articles
from . import study as s
from .study import c

INDEX = "649645e4b8122fa98a854a97eb6c8371c5d26df3fe86cd42ec978c0b05381a6f"
COURSE = c.E / "training.json"
WINDOW = 48


def norm(value):
    return "".join(x for x in ud.normalize("NFKC", value).casefold() if x.isalnum())


def excerpts(value):
    text = norm(value)
    return (text[i : i + WINDOW] for i in range(len(text) - WINDOW + 1))


def scan(wanted):
    train = c.read(COURSE, teacher.TRAIN)
    hits = Counter()
    lengths = Counter()
    n = 0
    for row in c.consume(c.W / "training.jsonl.gz", train["training"]):
        n += 1
        for key in ("page", "question", "answer"):
            x = row.get(key)
            if isinstance(x, str):
                lengths[key] += 1
                if len(x) >= WINDOW // 3:
                    for w in excerpts(x):
                        if w in wanted:
                            hits.update(wanted[w])
    assert n == 32768
    return hits, dict(rows=n, fields=lengths, training_sha256=train["training"])


def normalize(src):
    p = re.sub(r"<!--.*?-->", "", src, flags=re.S)
    p = re.sub(
        r"<ref\b[^>]*?/>|<ref\b[^>]*>.*?</ref>|<gallery\b[^>]*>.*?</gallery>",
        "",
        p,
        flags=re.S | re.I,
    )
    p = re.sub(
        r"^\s*\[\[(?:File|Image|媒体|檔案|档案|文件|图像|圖片):.*$",
        "",
        p,
        flags=re.I | re.M,
    )
    p = articles.DATE.split(p, maxsplit=1)[-1].lstrip("} \n\r\t")
    p = re.split(
        r"(?mi)^\s*(?:==|\{\{\s*(?:publish|source|review|image|sisters|WNIR)|\[\[(?:Category|分类|分類):)",
        p,
    )[0]
    p = re.sub(
        r"\{\{\s*w\s*\|([^{}]+)\}\}", lambda m: m[1].split("|")[-1], p, flags=re.I
    )
    p = re.sub(
        r"\[\[([^\[\]]+)\]\]",
        lambda m: m[1].split("|")[-1].lstrip(":").removeprefix("w:"),
        p,
    )
    p = re.sub(r"\[https?://[^\] ]+(?:\s+([^\]]+))?\]", lambda m: m[1] or "", p)
    p = re.sub(r"'{2,5}|</?(?:b|i|small|big|span)[^>]*>", "", p, flags=re.I)
    p = p.replace("[[", "").replace("]]", "")
    return "".join(line.strip() for line in html.unescape(p).splitlines()).strip()


def lead(item):
    if "報紙頭條" in item["title"] or "报纸头条" in item["title"]:
        return None, "headlines"
    p = normalize(item["body"])
    # Do not use a fragment following malformed markup.
    p = re.split(r"[<>{}|\[\]]", p, 1)[0]
    ends = list(re.finditer(r"""[。！？](?:[」』”])?""", p[:420]))
    if not ends or ends[-1].end() < 100:
        return None, "length"
    p = p[: ends[-1].end()]
    if not ink.supported(p, True):
        return None, "print"
    return p, None


def catalogue(rows):
    seen = set()
    kept = []
    labels = []
    wanted = {}
    for item in rows:
        rec = {k: v for k, v in item.items() if k not in ("body", "title")}
        assert item["id"] not in seen
        seen.add(item["id"])
        text, why = lead(item)
        labels.append(rec)
        if why:
            rec["excluded"] = why
            continue
        rec.update(characters=len(text), lead=c.digest(text.encode()))
        for word in excerpts(text):
            wanted.setdefault(word, set()).add(item["id"])
        kept.append((item, text, rec))
    hits, info = scan(wanted)
    info["windows"] = len(wanted)
    ok = []
    for item, text, rec in kept:
        if hits[item["id"]]:
            rec["excluded"] = "course"
        else:
            rec["eligible"] = len(ok)
            ok.append(dict(rec, text=text, title=item["title"]))
    return labels, info, ok


def shortlist():
    rows = c.read(s.W / "wiki.json", INDEX)
    labels, info, ok = catalogue(rows)
    for x in ok:
        print(x["eligible"], x["id"], x["characters"], x["text"][:20])
    print(info, Counter(row.get("excluded", "ok") for row in labels))
    print(c.save(s.W / "leads.json", ok))


def main():
    t = s.begin("sources")
    b = s.bind(s.R / "prepare.py", s.R / "articles.py", COURSE, teacher.R / "study.py")
    rows = sorted(articles.read_dump(), key=lambda x: x["rank"])
    assert rows == c.read(s.W / "wiki.json", INDEX)
    labels, info, ok = catalogue(rows)
    assert ok == c.read(s.W / "leads.json")
    s.publish(
        "sources",
        t,
        b,
        initial_projection="7a5e94a5d8edc814283bcdb57e568313f835a1e82bb3d9f955665296d6b81140",
        initial_count=32,
        corrections="Use the span after date markup, allow the simplified file prefix and literal bare addresses. No questions drafted before the correction.",
        dump=s.DUMP,
        sha1_release=s.RELEASE,
        index=INDEX,
        projection=c.sha(s.W / "leads.json"),
        screen=info,
        roster=labels,
        counts=Counter(row.get("excluded", "ok") for row in labels),
    )


if __name__ == "__main__":
    main()
