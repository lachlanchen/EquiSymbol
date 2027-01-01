"""Authenticate the claim about the pixels separately from answer quality."""

from collections import defaultdict
import statistics
import sys
from zipfile import ZipFile
from PIL import Image

from equisymbol.paired_stream import PairedStrip
from radial.ilm.tokens import lexicon
from research.open_reading import grade, corpus as d

from . import study as s, emit as e
from .study import c, book

DETAIL = "accuracy.jsonl.gz"
ALL = (*s.ARMS, "companion")


def packets(item, image, stream, model):
    payload = item["record"]
    if payload is None:
        assert item.get("error") and not item["repeat"]
        return 0, 0
    address = "%s.%d.%s" % (item["id"], item["side"], item["arm"])
    assert item["packet"] == address + ".eqr"
    data = stream.read(item["packet"])
    assert c.digest(data) == payload["eqr_sha256"] and payload["model"] == model
    pair = PairedStrip.loads(data)
    assert pair.original.fingerprint == payload["original"]["sha256"]
    assert pair.reading.fingerprint == payload["proposed"]["sha256"]
    a, b = payload["bounds"]
    assert 0 <= a < b <= payload["page"]["count"]
    assert b - a == len(pair) == payload["count"] <= 96
    assert payload["page"]["count"] + payload["question"]["count"] <= d.CAP
    assert payload["page"]["text"][a:b] == payload["text"]
    codec = lexicon()
    reading = "".join(codec.known(g) or "\ufffc" for g in pair.reading.cells)
    assert reading == payload["text"]
    if item["arm"] != "typed":
        with Image.open(image) as photo:
            page = photo.convert("RGBA")
        for ink, rect in zip(pair.original.cells, payload["cuts"], strict=True):
            x, y, r, t = rect[:4]
            assert 0 <= x < r <= page.width and 0 <= y < t <= page.height
            cut = page.crop((x, y, r, t))
            assert cut.size == (ink.width, ink.height) and ink.rgba == cut.tobytes()
    else:
        assert pair.original.fingerprint == pair.reading.fingerprint
        assert not payload["cuts"]
    if "reuse_error" in item:
        assert not item["repeat"]
    else:
        second = stream.read(address + ".reuse.eqr")
        assert c.digest(second) == item["reuse_sha256"]
        assert item["repeat"] == (second == data and item["reuse_text"] == reading)
    return len(pair), int(item["arm"] != "typed") * len(pair)


def distribution(rows):
    scores = [row["exact"] for row in rows]
    out = defaultdict(list)
    for row in rows:
        out[row["id"]].append(row["exact"])
    assert len(rows) == 16 and len(out) == 8 and all(len(v) == 2 for v in out.values())
    return dict(
        exact=sum(scores),
        questions=len(rows),
        f1=statistics.mean(r["f1"] for r in rows),
        both=sum(all(v) for v in out.values()),
        refused=sum(not x["emitted"] for x in rows),
        reused=sum(r["repeat"] for r in rows),
        mean_s=statistics.mean(r["wall"] for r in rows),
        median_s=statistics.median(r["wall"] for r in rows),
    )


def summarize(results, transcripts):
    data = {}
    for lang in s.LANGS:
        rows = [r for r in results if r["lang"] == lang]
        arms = {a: [r for r in rows if r["arm"] == a] for a in ALL}
        groups = {k: distribution(v) for k, v in arms.items()}
        diffs = {}
        for k, v in arms.items():
            if k == "screen":
                continue
            gap = []
            for a, b in zip(arms["screen"], v, strict=True):
                assert (a["id"], a["side"]) == (b["id"], b["side"])
                gap.append(a["exact"] - b["exact"])
            diffs[k] = dict(gains=gap.count(1), losses=gap.count(-1))
        z = [out for k, out in transcripts.items() if k.endswith("-" + lang)]
        assert len(z) == 8
        cer = {k: sum(e[k] for e in z) for k in z[0]}
        cer["cer"] = cer["edits"] / cer["chars"]
        cer["no_spaces"] = cer["compact_edits"] / cer["compact_chars"]
        first = groups["screen"]
        reuse = all(v["refused"] + v["reused"] == 16 for v in groups.values())
        passes = (
            first["exact"] >= 8
            and first["exact"]
            > max(groups[arm]["exact"] for arm in ("companion", "exchange"))
            and first["both"] >= 1
            and reuse
        )
        data[lang] = dict(
            arms=groups, screen_advantage=diffs, transcription=cer, qualified=passes
        )
    together = {}
    for k in ALL:
        groups = defaultdict(list)
        for r in results:
            if r["arm"] == k:
                groups[(r["id"].rsplit("-", 1)[0], r["side"])].append(r["exact"])
        counts = {i: sum(sum(x) == i for x in groups.values()) for i in range(4)}
        assert sum(counts.values()) == 16 and all(len(x) == 3 for x in groups.values())
        together[k] = {str(i): v for i, v in counts.items()}
    return data, together


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "emit.py",
        s.R / "reserve.py",
        book.R / "grade.py",
        book.R / "corpus.py",
        "equisymbol/paired_stream.py",
        *book.TILES,
        c.check(s.path("outputs"), pin),
    )
    out = s.read("outputs", pin)
    plan = s.read("reservation", out["reservation"])
    cli = book.read("python", out["cli"])
    assert out["model"] == cli["model"]
    pictures = {x["id"]: p for x, p, _ in s.pages(plan)}
    ledger = list(c.consume(s.W / e.RECORDS, out["files"][e.RECORDS]))
    requests = {(a["id"], a["side"], a["arm"]): a for a in ledger}
    assert len(requests) == len(ledger) == out["n"] == 144
    columns = {}
    marks = checked = 0
    with ZipFile(c.check(s.W / e.PACKETS, out["files"][e.PACKETS])) as z:
        assert (
            len(set(z.namelist()))
            == len(z.namelist())
            == sum(
                int(x["record"] is not None) * (1 + int("reuse_error" not in x))
                for x in ledger
            )
        )
        for case in plan["sources"]:
            key = case["id"]
            for side in (0, 1):
                for arm in s.ARMS:
                    x = requests[(key, side, arm)]
                    who = case["donor"] if arm == "exchange" else key
                    assert x["source"] == who and x["lang"] == case["lang"]
                    n, photos = packets(x, pictures[who], z, out["model"])
                    marks += n
                    checked += photos
                    if not n:
                        continue
                    rec = x["record"]
                    page = (arm == "typed", who)
                    assert columns.setdefault(page, rec["page"]) == rec["page"]
                    assert rec["question"]["count"] == len(rec["question"]["text"])
    references = c.read(s.W / "references.json", plan["references"])
    gold = {(x["id"], x["side"]): x for x in references}
    assert len(gold) == len(references) == 48
    scores = []
    transcriptions = {}
    for case, _, source in s.pages(plan):
        key = case["id"]
        lang = case["lang"]
        transcriptions[key] = grade.distance(columns.get((False, key)), source)
        for i, text in enumerate(case["queries"]):
            q = gold[(key, i)]
            assert text == q["question"] and all(
                v and v in source for v in q["answers"]
            )
            for arm in ALL:
                x = requests[
                    (key, 1 - i, "screen") if arm == "companion" else (key, i, arm)
                ]
                v = x["record"]
                y = grade.judge(v["text"] if v else "", q["answers"], s.label(lang))
                scores.append(
                    dict(
                        id=key,
                        lang=lang,
                        side=i,
                        arm=arm,
                        emitted=v is not None,
                        repeat=x["repeat"],
                        wall=x["wall"],
                        **y,
                    )
                )
    data, together = summarize(scores, transcriptions)
    detail = c.rows(s.A / DETAIL, scores)
    s.finish(
        "result",
        t,
        b,
        marks=marks,
        photo_marks=checked,
        outputs=pin,
        reservation=out["reservation"],
        model=out["model"],
        summary=data,
        across_scripts=together,
        items=detail,
        emitted=sum(x["record"] is not None for x in ledger),
        reused=sum(x["repeat"] for x in ledger),
        call_time_s=sum(x["wall"] for x in ledger),
        reuse_time_s=sum(x.get("reuse_wall", 0) for x in ledger),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
