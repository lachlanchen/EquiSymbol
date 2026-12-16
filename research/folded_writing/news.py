"""Original WMT19 news directions. No page or answer text is released."""

from collections import Counter
from html import unescape
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import tarfile
from time import perf_counter
import sys

import numpy as np

from research.context_writing import reserve as first
from research.glyph_law import inputs as data
from research.stream_legend import sha, read, write

base = first.base
norm = base.panel.norm
PUBLIC = Path("evidence/stream-v1/folded-writing/")
LOCAL = Path(".local/stream-v1/folded-writing/")
PLAN = PUBLIC / "news.md"
REGISTER = "378864afadd248fabe76105ee66728a0b5fad22bf595896066e8d64bc53a3542"
PREVIOUS = "c5a6cd979a6006d169bc5db320edef8f3457d3ee2d196173a82e883ce77ace17"
SOURCE = LOCAL / "wmt19.tgz"
SOURCE_SHA = "5ef66d76e183ed40450086ad6fa7beccda1fbb290c5556b93273d515fd6683fb"
MANIFEST = PUBLIC / "news.json"
PANEL = LOCAL / "news"
ORDER = (("zh", "en"), ("en", "zh"))
NUMBER = dict(zh=(163, 2000), en=(123, 1997))


def markup(content, language):
    parts = []
    docs = set()
    doc = None
    for line in content.decode("utf-8").splitlines():
        line = line.strip()
        if line.startswith("<doc "):
            if doc is not None:
                raise ValueError("Nested document")
            doc = re.search(r'\bdocid="([^"]+)"', line).group(1)
            if doc in docs or f'origlang="{language}"' not in line:
                raise ValueError("Repeated document or wrong direction")
            docs.add(doc)
            last = 0
        elif line.startswith("<seg "):
            m = re.fullmatch(r'<seg id="(\d+)">(.*)</seg>', line)
            if doc is None or not m or int(m[1]) != last + 1:
                raise ValueError("Unordered segment")
            last += 1
            sentence = re.sub(
                r"&(?:#\d+|#[xX][a-fA-F\d]+|[A-Za-z][\w]*);", lambda m: unescape(m[0]), m[2]
            ).strip()
            parts.append((doc, last, sentence))
        elif line == "</doc>":
            if doc is None or last == 0:
                raise ValueError("Empty document")
            doc = None
        elif line not in ("", "<p>", "</p>", "</srcset>", "</refset>") and not line.startswith(
            ("<srcset ", "<refset ")
        ):
            raise ValueError("Unknown SGML tag")
    if doc is not None:
        raise ValueError("Unclosed document")
    return parts, len(docs)


def original():
    if not __debug__ or sha(SOURCE) != SOURCE_SHA:
        raise ValueError("Require original task archive")
    with tarfile.open(SOURCE) as source:
        for lang, other in ORDER:
            root = "sgm/newstest2019-" + lang + other + "-"
            a, na = markup(source.extractfile(root + "src." + lang + ".sgm").read(), lang)
            b, nb = markup(source.extractfile(root + "ref." + other + ".sgm").read(), lang)
            assert (na, len(a)) == (nb, len(b)) == NUMBER[lang]
            for j, ((doc, unit, s), (match, k, t)) in enumerate(zip(a, b, strict=True)):
                assert (doc, unit) == (match, k)
                key = base.digest(f"WMT19/{lang}/{doc}/{unit}\n" + s + "\n" + t)
                yield dict(
                    source=lang,
                    direction=other,
                    doc=doc,
                    segment=unit,
                    index=j,
                    key=key,
                    **{lang: s, other: t},
                )


def repeated():
    old = first.approved(PREVIOUS)
    blocked, pins = base.avoid()
    sources = []
    for path, name, spec in (
        (base.LOCAL, "origins", read(base.MANIFEST)),
        (first.prior.SOURCE, "rows", read(first.prior.PANEL)),
        (first.latest.SOURCE, "rows", read(first.latest.PANEL)),
        (first.DATA, "rows", old),
    ):
        f = path / (name + ".json")
        assert sha(f) == (spec["files"][name] if "files" in spec else spec["assets"][name])
        rows = read(f)
        blocked.update(first.latest.vocabulary(rows))
        sources.append((len(rows), sha(f)))
    assert [n for n, d in sources] == [256, 1024, 224, 256]
    return blocked, dict(earlier=pins, visual=sources)


def candidates(blocked):
    rows = []
    report = {k: Counter() for k, _ in ORDER}
    tok = base.old.native_codec()
    for r in original():
        counts = report[r["source"]]
        a, b = r["en"], r["zh"]
        if not re.search("[A-Za-z]", a) or not re.search("[\u3400-\u9fff]", b):
            counts["script"] += 1
        elif (
            min(len(base.search.retained(a)), len(base.search.retained(b))) < 8
            or max(len(a), len(b)) > 191
        ):
            counts["width"] += 1
        elif norm(a) in blocked or norm(b) in blocked:
            counts["earlier"] += 1
        elif base.chat(r[r["source"]], r["direction"], tok) is None:
            counts["clipped"] += 1
        else:
            counts["screen"] += 1
            rows.append(r)
    for lang in report:
        assert sum(report[lang].values()) == NUMBER[lang][1]
    return rows, report


def keep(rows, hits, previous):
    if hits.dtype != np.bool_ or hits.shape != (len(rows), 2):
        raise ValueError("Require both occurrence indicators")
    original = set(previous)
    answer = []
    stats = {lang: Counter() for lang, _ in ORDER}
    for r, (a, b) in zip(rows, hits, strict=True):
        c = stats[r["source"]]
        forms = {norm(r["en"]), norm(r["zh"])}
        if a or b:
            c["overlap"] += 1
            continue
        if len(forms) != 2 or original & forms:
            c["duplicate"] += 1
            continue
        c["selected"] += 1
        original.update(forms)
        answer.append(r)
    assert len(original) == len(previous) + 2 * len(answer)
    result = {}
    for lang, to in ORDER:
        o = [v for v in answer if v["source"] == lang]
        result[lang] = dict(**stats[lang], documents=len({v["doc"] for v in o}), target=to)
    return answer, result


def format_rows(rows):
    tok = base.old.native_codec()
    prompts = []
    refs = []
    for row in rows:
        src, lang = row["source"], row["direction"]
        key = row["key"]
        uid = base.digest("send/" + key + "/" + lang)
        prompts.append(dict(id=uid, **base.chat(row[src], lang, tok)))
        refs.append(
            dict(
                id=uid,
                key=key,
                source=src,
                direction=lang,
                doc=row["doc"],
                segment=row["segment"],
                index=row["index"],
                answer=row[lang],
            )
        )
    assert len({v["id"] for v in prompts}) == len(prompts)
    return prompts, refs


def links():
    if sha(PLAN) != REGISTER or sha(SOURCE) != SOURCE_SHA or not __debug__:
        raise ValueError("Changed news source or protocol")
    return dict(
        register=REGISTER,
        source=SOURCE_SHA,
        previous=PREVIOUS,
        code=sha(__file__),
        projection=sha(first.__file__),
        loader=sha(first.latest.__file__),
    )


def verify(pin):
    if not pin or sha(MANIFEST) != pin:
        raise ValueError("Authenticate both news directions")
    info = read(MANIFEST)
    assert info["binding"] == links()
    for k in ("rows", "prompts", "answers", "proof"):
        assert sha(PANEL / (k + ".json")) == info["files"][k]
    return info


def inputs(pin):
    n = verify(pin)["count"]
    rows = read(PANEL / "prompts.json")
    if n != len(rows) or any(set(r) != {"id", "tokens", "prompt"} for r in rows):
        raise ValueError("Unexpected news inputs")
    return rows


def main(pin):
    start = perf_counter()
    owner = data.bounds(8, False)
    if pin != REGISTER or MANIFEST.exists() or PANEL.exists():
        raise ValueError("Require registered, unpublished panel")
    fixed = links()
    blocked, prior = repeated()
    info = base.bindings(prior["earlier"])
    rows, counts = candidates(blocked)
    print("news", counts, flush=True)
    ledger, proof, hits = base.screen(rows)
    chosen, selection = keep(rows, hits, blocked)
    assert int(hits.any(axis=1).sum()) == sum(v.get("overlap", 0) for v in selection.values())
    assert sum(x["screen"] for x in counts.values()) == len(rows)
    for lang, _ in ORDER:
        assert sum(counts[lang].values()) == NUMBER[lang][1]
        assert (
            sum(selection[lang].get(k, 0) for k in ("overlap", "duplicate", "selected"))
            == counts[lang]["screen"]
        )
    prompts, refs = format_rows(chosen)
    assert links() == fixed and info == base.bindings(prior["earlier"])
    with TemporaryDirectory(dir=LOCAL) as temp:
        dest = Path(temp) / "ready"
        dest.mkdir()
        files = {}
        for k, x in dict(
            prompts=prompts, rows=chosen, answers=refs, proof=dict(witnesses=proof, hits=hits.tolist())
        ).items():
            path = dest / (k + ".json")
            write(path, x)
            files[k] = sha(path)
        cost = base.receipt(owner, start)
        assert not cost["swap_bytes"] and cost["seconds"] < 5400
        result = dict(
            binding=fixed,
            previous=prior,
            sources=info,
            raw=NUMBER,
            eligibility=counts,
            corpus=ledger,
            choice=selection,
            files=files,
            count=len(chosen),
            cost=cost,
            qualified=all(
                x["documents"] >= 100 and x.get("selected", 0) >= 256 for x in selection.values()
            ),
        )
        dest.rename(PANEL)
        write(MANIFEST, result)
    assert inputs(sha(MANIFEST)) == prompts
    print("terminal", sha(MANIFEST), result["qualified"], len(chosen), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
