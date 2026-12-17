"""Original WMT20 news directions. No page or answer text is released."""

from collections import Counter
from research.folded_writing import news as old
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import tarfile
from time import perf_counter
import sys


from research.context_writing import reserve as first
from research.glyph_law import inputs as data
from research.stream_legend import sha, read, write

base = first.base
norm = base.panel.norm
PUBLIC = Path("evidence/stream-v1/tied-writing/")
LOCAL = Path(".local/stream-v1/tied-writing/")
PLAN = PUBLIC / "news.md"
REGISTER = "b7ddfc75e18407c9a3f614b9e674ec3d588fda11808026eb63b32def53171b8a"
PREVIOUS = "06632bdb056e92b3c8da6498a9e984435aeabb74489673fff78c71b4a4aaade7"
SOURCE = LOCAL / "wmt20.tgz"
SOURCE_SHA = "22b23a6e59d77d0987b8a01b5dbc3794feccdb5e37bfc5c6094df6bdbe943f6e"
MANIFEST = PUBLIC / "news.json"
PANEL = LOCAL / "news"
ORDER = (("zh", "en"), ("en", "zh"))
NUMBER = dict(zh=(155, 2000), en=(130, 1418))


markup, keep, format_rows = old.markup, old.keep, old.format_rows


def original():
    if not __debug__ or sha(SOURCE) != SOURCE_SHA:
        raise ValueError("Require original task archive")
    with tarfile.open(SOURCE) as source:
        for lang, other in ORDER:
            root = "sgm/newstest2020-" + lang + other + "-"
            a, na = markup(source.extractfile(root + "src." + lang + ".sgm").read(), lang)
            b, nb = markup(source.extractfile(root + "ref." + other + ".sgm").read(), lang)
            assert (na, len(a)) == (nb, len(b)) == NUMBER[lang]
            for j, ((doc, unit, s), (match, k, t)) in enumerate(zip(a, b, strict=True)):
                assert (doc, unit) == (match, k)
                key = base.digest(f"WMT20/{lang}/{doc}/{unit}\n" + s + "\n" + t)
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
    blocked, pins = old.repeated()
    ledger = old.verify(PREVIOUS)
    rows = read(old.PANEL / "rows.json")
    assert len(rows) == ledger["count"] == 2602
    before = len(blocked)
    for row in rows:
        blocked.update(norm(row[k]) for k in ("en", "zh"))
    assert len(blocked) - before == 2 * len(rows)
    pins["news"] = dict(
        release=PREVIOUS, rows=ledger["files"]["rows"], extra_forms=len(blocked) - before
    )
    return blocked, pins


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


def links():
    if sha(PLAN) != REGISTER or sha(SOURCE) != SOURCE_SHA or not __debug__:
        raise ValueError("Changed news source or protocol")
    return dict(
        register=REGISTER,
        source=SOURCE_SHA,
        previous=PREVIOUS,
        code=sha(__file__),
        previous_code=sha(old.__file__),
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
