"""Make private paper lessons from the published disjoint development split."""

from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import re
import subprocess
import sys
import textwrap

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from equisymbol import language, learn_pages as learn
from radial.stream_folio import png
from research.ink_prediction import study as previous
from research.question_contrast import study as contrast
from research.sightline import checkout
from research.visual_dialogue import common as c
from . import study as s

REVISION = "7d455a5a707b96341ef72aff9428749d443d8aa9"
ROOT = Path.home() / ".cache/equisymbol/local-lessons/WikiTableQuestions"
SPLITS = {
    "dev": "5e7466e7f4bcf0fa704b839c2bde464b2f33bdc095333b1aaa2bb44458dbf98b",
    "train": "9bb0956413ef9bf88056b31174e414916b9a7ce758b789e22748e21ed32c1fe1",
}
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
INSTRUCTION = " Give the answer only."
PREFIX = "lessons/1200491/"


def rank(key):
    return c.digest(PREFIX + key)


def symbols(text):
    if "\\" in re.sub(r"\\[np\\]", "", text):
        raise ValueError("escape")
    return re.sub(
        r"\\([np\\])", lambda m: {"n": "\n", "p": "|", "\\": "\\"}[m[1]], text
    )


def source_files():
    files = {}
    result = {}
    for split, pin in SPLITS.items():
        f = f"data/random-split-1-{split}.tsv"
        lines = c.check(ROOT / f, pin).read_text().split("\n")
        assert lines[0] == "id\tutterance\tcontext\ttargetValue"
        pool = defaultdict(list)
        unique = set()
        files[f] = pin
        for line in lines[1:]:
            if not line:
                continue
            name, question, context, target = line.split("\t")
            assert name not in unique and re.fullmatch(
                r"csv/[0-9]+-csv/[0-9]+\.csv", context
            )
            unique.add(name)
            pool[context].append((name, question, target))
            path = context[:-4] + ".tsv"
            if path not in files:
                files[path] = c.sha(ROOT / path)
        result[split] = pool
    assert not result["dev"].keys() & result["train"].keys()
    assert (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
        == REVISION
    )
    trees = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "HEAD", "csv", "data"], cwd=ROOT
    )
    assert set(files) <= set(trees.decode().splitlines())
    subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", "csv", "data"], cwd=ROOT, check=True
    )
    return result, c.digest(learn.encoded(files))


@lru_cache(maxsize=1)
def available():
    with TTFont(FONT) as ft:
        return frozenset(ft.getBestCmap())


@lru_cache(maxsize=1)
def face():
    return ImageFont.truetype(str(FONT), 19, layout_engine=ImageFont.Layout.BASIC)


def cell(value):
    if any(
        ord(cp) not in available() or not cp.isprintable() for cp in value if cp != "\n"
    ):
        raise ValueError("unavailable glyph")
    # Preserve every visible scalar and any explicit line breaks.
    lines = []
    for raw in value.split("\n"):
        parts = textwrap.wrap(
            raw,
            width=26,
            replace_whitespace=False,
            drop_whitespace=False,
            break_long_words=True,
            break_on_hyphens=False,
        ) or [""]
        if "".join(parts) != raw:
            raise ValueError("dropped text")
        for part in parts:
            box = face().getbbox(part)
            lines.append((part, box))
    return lines


def grid(key):
    raw = (ROOT / (key[:-4] + ".tsv")).read_text().rstrip("\n").split("\n")
    if not 2 <= len(raw) <= 40:
        raise ValueError("row count")
    rows = [[symbols(v) for v in x.split("\t")] for x in raw]
    if not 2 <= len(rows[0]) <= 12 or len({len(r) for r in rows}) != 1:
        raise ValueError("width")
    return rows


def render(rows):
    data = [[cell(value) for value in r] for r in rows]
    heights = [max(len(c) for c in row) * 27 + 10 for row in data]
    widths = [
        max(25, max(box[2] - box[0] for col in cols for _, box in col)) + 18
        for cols in zip(*data, strict=True)
    ]
    size = sum(widths) + 25, sum(heights) + 25
    if max(size) > 2800 or size[0] * size[1] > 3200000:
        raise ValueError("paper overflow")
    sheet = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(sheet)
    y = 12
    for i, (row, h) in enumerate(zip(data, heights, strict=True)):
        x = 12
        for col, w in zip(row, widths, strict=True):
            draw.rectangle(
                (x, y, x + w, y + h),
                outline="#61727c",
                fill="#deebf2" if not i else "white",
            )
            for j, (value, (x0, y0, x1, y1)) in enumerate(col):
                if y1 - y0 > 27 or x1 - x0 > w - 10:
                    raise ValueError("clipped")
                if value.strip():
                    start = (x + 9 - x0, y + 5 + 27 * j + (27 - y1 + y0) // 2 - y0)
                    draw.text(start, value, font=face(), fill="black")
            x += w
        y += h
    return png(sheet)


def old_questions(pin):
    obj = c.read(c.E / "training.json", previous.TRAIN)
    old = {
        c.normalize(q["question"])
        for q in c.consume(c.W / "training.jsonl.gz", obj["training"])
        if q.get("question") and isinstance(q["question"], str)
    }
    study = contrast.read("data", pin)
    key = "lessons.jsonl.gz"
    newer = {
        q["sha"]
        for r in c.consume(contrast.FOLDER / key, study["files"][key])
        for q in r["examples"]
    }
    from research.question_contrast import corpus, fetch
    import pyarrow.parquet as pq

    matched = set()
    canonical = set()
    for file, (_, pin) in fetch.FILES.items():
        if file.startswith("train-"):
            p = c.check(contrast.ORIGINALS / file, pin)
            for source in (
                pq.ParquetFile(p)
                .read(columns=["qa_pairs"], use_threads=False)
                .to_pylist()
            ):
                for question in corpus.cases(source["qa_pairs"], False):
                    if question["sha"] in newer:
                        matched.add(question["sha"])
                        canonical.add(c.normalize(question["q"]))
    assert matched == newer and old
    return old, canonical


def select(pool, dev, previous_questions, other, new=None):
    quota = 192 if dev else 2048
    seen = set()
    sheets = set()
    report = Counter()
    pairs = []
    questions = set()
    keys = []
    lessons = []
    case_tags = []
    dimensions = []
    for key in sorted(pool, key=rank):
        if len(pairs) >= quota or len(lessons) >= quota:
            break
        report["tables"] += 1
        try:
            rows = grid(key)
            fingerprint = c.digest(
                learn.encoded([[c.normalize(x) for x in row] for row in rows])
            )
            if fingerprint in seen or (new and fingerprint in new[1]):
                raise ValueError("matching table")
            paper = render(rows)
            ink = c.digest(paper)
            if ink in sheets or (new and ink in new[2]):
                raise ValueError("matching pixels")
        except ValueError as e:
            report[str(e)] += 1
            continue
        seen.add(fingerprint)
        sheets.add(ink)
        current = set()
        proposals = []
        for address, line, text in sorted(pool[key], key=lambda x: rank(x[0])):
            if len(proposals) >= (2 if dev else 4):
                break
            report["items"] += 1
            try:
                if "|" in text:
                    raise ValueError("list")
                q, a = symbols(line).strip(), symbols(text).strip()
                if not (0 < len(q) <= 240 and 0 < len(a) <= 96):
                    raise ValueError("field lengths")
                norm = c.normalize(q)
                if norm in current:
                    raise ValueError("question repeated")
                if new and norm in new[0]:
                    raise ValueError("duplicate of evaluation")
                if dev and (norm in previous_questions or norm in other):
                    raise ValueError("earlier adaptation question")
                qtext = q + INSTRUCTION
                try:
                    codes = learn.answer_codes(a)
                    language.see(qtext)
                except (UnicodeError, ValueError, KeyError) as e:
                    raise ValueError("unsupported writing") from e
                assert codes[-1] == learn.surface.STOPS[-1]
            except ValueError as e:
                report[str(e)] += 1
                continue
            current.add(norm)
            proposals.append((address, qtext, a))
        if dev and (
            len(proposals) < 2
            or c.normalize(proposals[0][2]) == c.normalize(proposals[1][2])
        ):
            report["fewer than two different answers"] += 1
            continue
        if not proposals:
            report["no lesson"] += 1
            continue
        questions.update(current)
        s.write_png(s.W / "sheets" / (ink + ".png"), paper)
        tokens = {c.normalize(x) for row in rows for x in row}
        record = dict(
            ordinal=len(pairs), address=key, png=ink, table=fingerprint, questions=[]
        )
        dimensions.append((len(rows), len(rows[0])))
        for i, q, a in proposals:
            if dev:
                record["questions"].append(dict(id=i, question=q))
                keys.append(dict(id=i, answer=a, cell=c.normalize(a) in tokens))
            elif len(lessons) < quota:
                lessons.append(
                    dict(question=q, page_file="sheets/" + ink + ".png", answer=a)
                )
            case_tags.append(dict(address=key, png=ink, id=i))
        if dev:
            pairs.append(record)
    if dev:
        for i, r in enumerate(pairs):
            r["donor"] = pairs[(i + 1) % len(pairs)]["png"]
    else:
        lessons = lessons[: len(lessons) // 16 * 16]
    report["rows"] = len(keys) if dev else len(lessons)
    report["retained_tables"] = (
        len(pairs) if dev else len({v["page_file"] for v in lessons})
    )
    report["max_rows"] = max((x for x, _ in dimensions), default=0)
    report["max_columns"] = max((y for _, y in dimensions), default=0)
    return (
        (questions, seen, sheets),
        pairs,
        keys,
        lessons,
        report,
        case_tags[: report["rows"]],
    )


def main(mt):
    t = s.begin("data")
    inputs = checkout.list_files(s.L.read_text())
    bound = s.bind(
        *inputs,
        s.R / "prepare.py",
        FONT,
        "research/ink_prediction/study.py",
        "research/question_contrast/study.py",
        "research/question_contrast/corpus.py",
        "research/question_contrast/fetch.py",
        c.E / "training.json",
        contrast.path("data"),
    )
    old, other = old_questions(mt)
    mapping, inventory = source_files()
    a, p, k, _, dev, tags = select(mapping["dev"], True, old, other)
    print("evaluation", dev, flush=True)
    b, _, _, rows, stats, names = select(mapping["train"], False, old, other, a)
    assert not (a[0] & b[0] or a[1] & b[1] or a[2] & b[2])
    assert {x["id"] for x in tags}.isdisjoint(x["id"] for x in names)
    assert len(p) == len(k) // 2 and len(rows) % 16 == 0
    files = dict(
        train=c.install(s.TRAIN, lambda f: f.write(b"".join(map(learn.encoded, rows)))),
        panel=c.rows(s.PANEL, p),
        key=c.rows(s.KEY, k),
        addresses=c.rows(s.W / "addresses.jsonl.gz", tags + names),
    )
    print("training", stats, flush=True)
    ready = len(p) >= 64 and len(rows) >= 512
    if ready:
        src, marks = learn.inspect(s.TRAIN)
        assert [learn.signature(q) for q in learn.read_rows(src, marks)] == marks
        files["order"] = c.digest(learn.encoded(marks))
    s.publish(
        "data",
        t,
        bound,
        files=files,
        ready=ready,
        revision=REVISION,
        upstream_inventory=inventory,
        input_files=len(inputs),
        project_bytes=sum(Path(f).stat().st_size for f in inputs),
        adapted=stats,
        evaluation=dev,
        previous_questions=len(old),
        training=previous.TRAIN,
        contrast=mt,
        instruction=INSTRUCTION,
        counts={name: len(v) for name, v in mapping.items()},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
