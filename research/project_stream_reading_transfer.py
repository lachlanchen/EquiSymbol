"""Reconstruct the previous print packets, unedited scans and translation stimuli before any projection."""

from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
from tempfile import TemporaryDirectory
import sys

from PIL import Image

from radial.stream_selection_base import lexicon
from radial.stream_folio import Folio, Glyph
from radial.stream_exchange import loads, dumps
from research import read_stream_paper_questions as paper
from research import cases_stream_visual_selection as packets
from research import reserve_stream_visual_selection as panel
from research import stream_reply_roster as parallel
from research.marks_stream_visual_selection import Face
from research.stream_exam_kit import load_rows, save_rows
from research.prepare_stream_reading_layer import LOCAL, PUBLIC
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

PUBLIC = PUBLIC / "transfer"
LOCAL = LOCAL / "transfer"
DIR = LOCAL / "stimuli"
PLAN = PUBLIC / "plan.md"
HERE = "research/project_stream_reading_transfer.py"
REPORT = PUBLIC / "inputs.json"
EXAM = "000cb567e79794fe71b2ca89e5270b9ab7d961d01bafe2431b988ceb43b61319"
PLANNED = "70924e2cd43c7c16998ec019f21a8c0f846e02c4deea25466a3169bd74f8ac06"
INK = "b05e9b8680a60f39fcbe843ad39f5ea3b6402a2de0ffaea4f0f6d2df4ff9782b"
NEWS = "2d619af3b676822efca628fe4f71db459d2fdc67fcd908892e9e585c33c6461a"
FORMATS = ("clean", "noisy")


def bind():
    return {
        p: sha(p)
        for p in [
            HERE,
            paper.SCRIPT,
            "research/cases_stream_visual_selection.py",
            "research/reserve_stream_visual_selection.py",
            "research/stream_reply_roster.py",
            "research/stream_exam_kit.py",
            "research/marks_stream_visual_selection.py",
            "radial/stream_exchange.py",
            "radial/stream_folio.py",
            "radial/stream_tape.py",
            "radial/stream_selection_base.py",
        ]
    }


def donors(group):
    fields = defaultdict(list)
    for r in group:
        fields[(r["task"], r["lang"], r["origin"])].append(r)
    for entries in fields.values():
        for i, r in enumerate(entries):
            other = next(
                (
                    v
                    for v in entries[i + 1 :] + entries[:i]
                    if v["unit"] != r["unit"] and v["source"] != r["source"]
                ),
                None,
            )
            if other is None:
                raise ValueError("Source has no unrelated partner")
            r["donor"] = other["id"]


def target_images(text, face):
    # A missing typeface drawing has its own physical placeholder. Label
    # agreement at those positions will be disallowed in the audit.
    out = []
    failed = []
    for j, c in enumerate(text):
        g = face.cell(c)
        if g is None:
            failed.append(j)
            g = Glyph.from_image(Image.new("L", (1, 1), 255))
        out.append(g)
    return Folio(tuple(out)), failed


def authenticated(joint, blob, k):
    if packets.h(blob) != k:
        raise ValueError("Misaddressed packet")
    view = joint.read(loads(blob, joint)).cells
    assert dumps(joint.encode(view)) == blob
    return view


def paired(joint, archive):
    face = Face("eval")
    sources = parallel.confirm(EXAM)
    raw = load_rows(parallel.RAW_STIMULI, sources["questions"])
    rows = [r for r in raw if r["task"] == "translate"]
    queries = parallel.inputs(sources, "translate", "native")
    seen = set()
    assert len(rows) == 256
    for i, (r, frozen) in enumerate(zip(rows, queries, strict=True)):
        token = r["id"]
        assert token == frozen["id"] and r["text"] == parallel.translation(r["source"], r["language"])
        assert "answers" not in r
        page, lost = target_images(r["source"], face)
        blob = dumps(joint.encode(page))
        k = packets.h(blob)
        restored = authenticated(joint, blob, k)
        assert restored.fingerprint == page.fingerprint
        assert all(g.text is None for g in restored.cells)
        if k not in seen:
            archive.writestr(k, blob)
            seen.add(k)
        yield dict(
            id="translate/" + str(i),
            request=token,
            index=i,
            unit=r["unit"],
            lang=r["language"],
            task="translate",
            origin=r["origin"],
            source=r["source"],
            print=k,
            missing=lost,
            prompts=[frozen["prompt"]],
            questions=[],
        )


def pictures(joint, pages, archive):
    original = panel.inputs(paper.sources.SOURCE)
    camera = {(r["id"], r["edition"]): r for r in pages}
    cases = packets.inputs(INK)
    docs = {(z["document"], z["view"], z["pair"]): z for z in cases if not z["title"]}
    for row in original:
        if row["track"] != panel.FRESH:
            continue
        i = row["index"]
        evidence = [docs[i, "print", j] for j in (0, 1)]
        first = evidence[0]["source"]
        assert first == evidence[1]["source"]
        asks = []
        for j, v in enumerate(evidence):
            for k in ["question", "source"]:
                f = v[k]
                if k == "source" and j == 1:
                    continue
                sheet = authenticated(joint, (packets.FOLDER / f).read_bytes(), f)
                assert len(sheet) == (
                    len(row["questions"][j]) if k == "question" else len(row["context"])
                )
                assert all(g.text is None for g in sheet.cells)
            asks.append(v["question"])
        auto = {}
        for name in FORMATS:
            data = camera[i, name]
            address = data.get("source")
            if address:
                crop = authenticated(joint, archive.read(address), address)
                assert crop.fingerprint == data["source_fp"]
            auto[name] = dict(
                file=address,
                original=data["image"],
                transcript=data.get("transcript"),
                cells=len(crop) if address else 0,
            )
        yield dict(
            id="read/" + str(i),
            index=i,
            unit=row["family"],
            lang=row["language"],
            task="read",
            origin="mlqa",
            source=row["context"],
            questions=row["questions"],
            print=first,
            ask=asks,
            camera=auto,
            prompts=[docs[i, "typed", j]["prompt"] for j in (0, 1)],
            missing=[],
        )


def load_ink(joint, rows):
    """Read only the input addresses. Physical deduplication is keyed by encoded packet."""
    bank = {}
    with ZipFile(paper.ROOT / "ink.zip") as auto, ZipFile(DIR / "translation.zip") as words:
        for row in rows:
            src = row["print"]
            if row["task"] == "translate":
                if src not in bank:
                    bank[src] = authenticated(joint, words.read(src), src).strip_labels()
            else:
                for k in [src, *row["ask"]]:
                    if k not in bank:
                        bank[k] = authenticated(
                            joint, (packets.FOLDER / k).read_bytes(), k
                        ).strip_labels()
                for slot in row["camera"].values():
                    k = slot["file"]
                    if k and k not in bank:
                        bank[k] = authenticated(joint, auto.read(k), k).strip_labels()
    return bank


def check(stamp):
    if not __debug__ or sha(REPORT) != stamp:
        raise ValueError("Require the release hash of the inputs")
    old = read(REPORT)
    assert old["bindings"] == bind() and old["plan"] == PLANNED == sha(PLAN)
    assert sha(paper.OUT) == old["camera"] and sha(paper.sources.DOC) == NEWS
    assert sha(packets.COMPLETE) == INK and sha(parallel.ROSTER) == EXAM
    assert all(sha(DIR / k) == pin for k, pin in old["files"].items())
    bank = list(load_rows(DIR / "sources.jsonl.gz", old["files"]["sources.jsonl.gz"]))
    assert len(bank) == 428 and len({z["id"] for z in bank}) == 428
    return bank


def main(plan, auto):
    unit = cpu()
    start = perf_counter()
    if plan != PLANNED or sha(PLAN) != plan or REPORT.exists() or DIR.exists():
        raise ValueError("Unexpected release or duplicate projection")
    pins = bind()
    data = paper.verify(auto)
    assert read(paper.OUT)["inputs"] == NEWS
    _, joint = lexicon()
    LOCAL.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=LOCAL) as tmp:
        dest = Path(tmp)
        with ZipFile(paper.ROOT / "ink.zip") as collection:
            requests = list(pictures(joint, data, collection))
        assert len(requests) == 172 and len({z["unit"] for z in requests}) == 172
        with ZipFile(dest / "translation.zip", "w", compression=ZIP_DEFLATED) as archive:
            requests.extend(paired(joint, archive))
        donors(requests)
        assert len(requests) == 428
        assert len({r["id"] for r in requests}) == len(requests)
        counts = Counter()
        for r in requests:
            key = r["origin"] + "_" + r["lang"]
            counts[key] += 1
            counts[key + "_cells"] += len(r["source"])
            counts[key + "_missing"] += len(r["missing"])
            for k, t in r.get("camera", {}).items():
                counts[key + "_" + k + "_cuts"] += t["cells"]
                counts[key + "_" + k + "_empty"] += int(not t["file"])
        save_rows(dest / "sources.jsonl.gz", requests)
        files = {f.name: sha(f) for f in dest.iterdir()}
        assert bind() == pins and sha(PLAN) == plan
        dest.rename(DIR)
    result = dict(
        plan=plan,
        camera=auto,
        pages=NEWS,
        print=INK,
        translation=EXAM,
        bindings=pins,
        files=files,
        counts=counts,
        cost=receipt(unit, start),
    )
    write(REPORT, result)
    assert check(sha(REPORT)) == requests
    print(sha(REPORT), counts, result["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
