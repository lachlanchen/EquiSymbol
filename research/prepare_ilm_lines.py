"""Prepare two WikiQA source cohorts and independent SQuAD training examples."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import re
import sys

from research import prepare_ilm_evidence as original
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt
from radial.stream_folio import LIMIT, Glyph, Folio
from radial.ilm import neighbourhood as methods

HOME = original.HOME / "lines"
LOCAL = original.LOCAL / "lines"
PLAN = HOME / "protocol.md"
INPUT = HOME / "preparation.json"
SOURCE = LOCAL / "source"
PREVIOUS = "ad845bf15dd076ff96f4138e668997366e5d644d96575b49e3001eaa60ae26d3"
PROTOCOL = "811fa769225f754d6869ecf303d846f05006840928f41f6f2623b5aa227db5a3"
TRANSFER = "WikiQACorpus/WikiQA-train.tsv"
SETS = ("repeated", "transfer")
FILES = ("teach.gz", "repeated.gz", "transfer.gz", "ink.bin", "teach.bin")
CODE = (
    "research/prepare_ilm_lines.py",
    "research/prepare_ilm_evidence.py",
    "research/enroll_stream_parallel.py",
    "research/count_reopened_pages.py",
    "radial/ilm/neighbourhood.py",
    "radial/ilm/overlap.py",
)
study = original.study
old = original.old


def source_lists():
    old_rows = original.records()
    extra = {}
    with ZipFile(original.RAW) as f, f.open(TRANSFER) as stream:
        assert next(stream).decode("utf-8-sig").strip().split("\t") == [
            "QuestionID",
            "Question",
            "DocumentID",
            "DocumentTitle",
            "SentenceID",
            "Sentence",
            "Label",
        ]
        for raw in stream:
            line = raw.rstrip(b"\r\n").rsplit(b"\t", 1)[0]
            uid, q, d, title, sid, s = line.decode("utf8").split("\t")
            a, b, c, choices = extra.setdefault(uid, (q, d, title, {}))
            assert (q, d, title) == (a, b, c) and sid not in choices and q and s
            choices[sid] = s
    assert not set(extra) & set(old_rows)
    return old_rows, extra


def partition(old_rows, extra):
    screen = old.Screen(old.normalize)
    docs = set()
    for q, d, title, entries in old_rows.values():
        screen.add(title, q, original.combine(entries.values())[0])
        docs.add(d)
    retained = {}
    why = Counter()
    for uid, entry in extra.items():
        q, d, title, entries = entry
        p, _ = original.combine(entries.values())
        reason = "document" if d in docs else screen.match(title, (q,), p)
        if reason:
            why[reason] += 1
        else:
            retained[uid] = entry
    screen.hit.cache_clear()
    return retained, why


def sentences(p):
    """Cut at a sentence stop followed by whitespace. Keep exact source coordinates."""
    start = 0
    for m in re.finditer(r"""[.?!]+["')\]]*(?=\s)""", p):
        end = m.end()
        yield start, end
        start = end
        while start < len(p) and p[start].isspace():
            start += 1
    if start < len(p):
        yield start, len(p)


def training(census, press, screen):
    for i, (title, para) in enumerate(old.named(study.books("en_train"))):
        qs = para["qas"]
        p = para["context"]
        reason = screen.match(title, [q["question"] for q in qs], p)
        if reason:
            census["blocked_" + reason] += len(qs)
            continue
        ranges = list(sentences(p))
        if len(p) > LIMIT or len(ranges) < 2:
            census["layout"] += len(qs)
            continue
        content = press.write(p)
        if content is None:
            census["page_font"] += len(qs)
            continue
        for num, x in enumerate(qs):
            query = x["question"]
            if not 1 <= len(query) <= methods.MAX_Q:
                census["query_length"] += 1
                continue
            q = press.write(query)
            if q is None:
                census["query_font"] += 1
                continue
            kind, spans = study.resolve(p, x)
            if kind not in {"short", "long"} or not spans:
                census["malformed"] += 1
                continue
            matches = [
                z for z, (lft, rgt) in enumerate(ranges) if all(lft <= a < b <= rgt for a, b in spans)
            ]
            if len(matches) != 1:
                census["answer_bounds"] += 1
                continue
            census["requests"] += 1
            census["regions"] += len(ranges)
            census["question_sites"] += len(q)
            census["page_sites"] += len(p)
            yield dict(pid=i, index=num, q=q, p=content, bounds=ranges, target=matches[0])


def seen(rows, press, census, *, repeated):
    equality = original.inputs(PREVIOUS) if repeated else None
    docs = {}
    for i, (uid, entry) in enumerate(rows.items()):
        q, d, title, choices = entry
        a, intervals = original.combine(choices.values())
        labels = press.write(q)
        page = press.write(a)
        reason = "ok"
        if labels is None or page is None:
            reason = "font"
        elif len(labels) > methods.MAX_Q or len(page) > LIMIT:
            reason = "length"
        if reason != "ok":
            labels = page = None
        refs = dict(
            uid=uid,
            doc=docs.setdefault(d, len(docs)),
            index=i,
            status=reason,
            bounds=intervals,
            q=labels,
            p=page,
        )
        if repeated:
            prev, _, _ = next(equality)
            assert all(prev[k] == v for k, v in refs.items() if k not in {"uid", "bounds"})
            assert [tuple(u) for u in prev["bounds"]] == intervals
        census[reason] += 1
        census["requests"] += 1
        census["documents"] = len(docs)
        census["regions"] += len(intervals)
        census["max_regions"] = max(census["max_regions"], len(intervals))
        yield refs
    if repeated:
        assert next(equality, None) is None


def bank(out, press):
    with out.open("xb") as f:
        for x in press.index:
            assert x.text is None and x.height == x.width == 33
            f.write(x.rgba)


def restore(file):
    raw = file.read_bytes()
    step = 33 * 33 * 4
    assert not len(raw) % step
    shapes = [Glyph(33, 33, raw[i : i + step]) for i in range(0, len(raw), step)]
    assert len(set(shapes)) == len(shapes)
    return [None] + shapes


def pins():
    assert sha(PLAN) == PROTOCOL and sha(original.META) == PREVIOUS
    return dict(
        plan=PROTOCOL,
        earlier=PREVIOUS,
        wiki=original.WIKI,
        squad=study.SOURCES["en_train"][1],
        code={k: sha(Path(k)) for k in CODE},
    )


def collected(pin, what=None):
    if not __debug__ or sha(INPUT) != pin:
        raise ValueError("Expected original external preparation digest")
    obj = read(INPUT)
    assert obj["bindings"] == pins() and set(obj["files"]) == set(FILES)
    assert all(sha(SOURCE / k) == obj["files"][k] for k in (FILES if what is None else what))
    return obj


def inputs(pin, part):
    if part not in SETS:
        raise ValueError("Unknown cohort")
    name = part + ".gz"
    src = collected(pin, [name, "ink.bin"])
    ink = restore(SOURCE / "ink.bin")
    for row in load_rows(SOURCE / name, src["files"][name]):

        def get(k):
            return Folio(tuple(ink[i] for i in row[k])) if row[k] is not None else None

        yield row, get("q"), get("p")


def main(plan, previous):
    start = perf_counter()
    c = cpu()
    assert __debug__ and not SOURCE.exists() and not INPUT.exists()
    assert plan == PROTOCOL and previous == PREVIOUS
    bindings = pins()
    repeated, extra = source_lists()
    transfer, why = partition(repeated, extra)
    group = {k: Counter() for k in ("teach", *SETS)}
    print("reservations", len(repeated), len(extra), len(transfer), dict(why), flush=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=LOCAL) as temporary:
        out = Path(temporary) / "files"
        out.mkdir()
        exam = original.Press("eval")
        for label, raw in zip(SETS, (repeated, transfer), strict=True):
            save_rows(out / (label + ".gz"), seen(raw, exam, group[label], repeated=label == "repeated"))
            print(label, group[label], flush=True)
        bank(out / "ink.bin", exam)
        small = (original.BANK / "palette.bin").read_bytes()
        assert (out / "ink.bin").read_bytes().startswith(small)
        train = original.Press("teach")
        screen = original.blocked(repeated | extra)
        save_rows(out / "teach.gz", training(group["teach"], train, screen))
        bank(out / "teach.bin", train)
        screen.hit.cache_clear()
        assert set(f.name for f in out.iterdir()) == set(FILES)
        for name in ("ink.bin", "teach.bin"):
            restore(out / name)
        report = dict(
            bindings=bindings,
            counts=group,
            excluded=why,
            total=len(extra),
            files={k: sha(out / k) for k in FILES},
            n_eval_shapes=len(exam.index),
            n_fit_shapes=len(train.index),
            cost=receipt(c, start),
        )
        assert report["cost"]["seconds"] < 3600 and report["cost"]["swap_bytes"] == 0
        assert len(transfer) + sum(why.values()) == len(extra)
        out.rename(SOURCE)
        write(INPUT, report)
        print(sha(INPUT), group["teach"], report["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
