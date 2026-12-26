"""Serialize and verify the actual movable spans of ink, separately from the answers."""

from collections import Counter
from PIL import Image, ImageChops
from zipfile import ZipFile, ZIP_STORED
from tempfile import TemporaryDirectory
from pathlib import Path
import sys
from radial.stream_folio import Folio, png
from equisymbol.visual_dialogue import ink
from . import study as s
from .study import c

ANNOTATIONS = "d41325da2cd1712f2ad3d1d0d7f74e946ee180299e79428852f843b449b12d2f"
# Detect the concentration on the same traveller, even at different events.
TRAVEL = {59915, 59880, 59783, 59913, 59580, 59663, 59565, 59694, 59788, 59778}
POSITIONAL = {59667, 59687, 59796, 59998, 59891, 59788}
PUBLIC = s.W / "input"
SRC = PUBLIC / "requests.jsonl.gz"
SHEETS = PUBLIC / "paper.zip"


def exchange(seq, x, y):
    (left, i), (j, right) = sorted((x, y))
    if not 0 <= left < i <= j < right <= len(seq):
        raise ValueError("Require distinct nonoverlapping spans")
    return seq[:left] + seq[j:right] + seq[i:j] + seq[left:i] + seq[right:]


def twins(lead, queries, keys):
    if len(set(queries)) != 2 or len(set(keys)) != 2:
        raise ValueError("Two questions and two targets are needed")
    words = ink.CLUSTERS.findall(lead)
    if "".join(words) != lead:
        raise ValueError("Cluster coverage")
    boundaries = [0]
    for ch in words:
        boundaries.append(boundaries[-1] + len(ch))
    spans = []
    for a in keys:
        if not a.strip() or lead.count(a) != 1 or any(a in q for q in queries):
            raise ValueError("A key is ambiguous or stated in a question")
        if lead.rindex(a) != lead.index(a):
            raise ValueError("Overlapping copies")
        start = lead.index(a)
        spans.append((boundaries.index(start), boundaries.index(start + len(a))))
    original = ink.typeset(lead, True)
    switched = Folio(exchange(original.cells, *spans))
    assert (
        len(original) == len(switched) and original.fingerprint != switched.fingerprint
    )
    assert Counter(x.digest for x in original.cells) == Counter(
        x.digest for x in switched.cells
    )
    other = "".join(exchange(words, *spans))
    assert switched == ink.typeset(other, True)
    for a in keys:
        assert other.count(a) == 1
    return (lead, other), (original, switched), spans


def pages(articles, questions):
    papers = [ink.compose(p) for p in articles]
    prompts = [ink.compose(ink.typeset(q, True)) for q in questions]
    height = max(x.height for x in papers)
    lower = max(x.height for x in prompts)
    margin = 12
    top = height + margin
    size = 960, top + lower
    results = []
    for q in prompts:
        visible = {}
        for view in s.VISUAL:
            canvas = Image.new("RGB", size, "white")
            p = papers[int(view == "swap")]
            if view != "no_article":
                canvas.paste(p, (0, 0))
            if view != "no_question":
                canvas.paste(q, (0, top))
            visible[view] = canvas
        diff = ImageChops.difference(visible["intact"], visible["swap"]).getbbox()
        assert diff and diff[-1] <= height
        for area, absent, same in [
            ((0, 0, size[0], height), "no_article", "no_question"),
            ((0, top, *size), "no_question", "no_article"),
        ]:
            assert (
                visible["intact"].crop(area).tobytes()
                == visible[same].crop(area).tobytes()
            )
            assert visible[absent].crop(area).convert("L").getextrema() == (255, 255)
        results.append(visible)
    for v in ("intact", "swap", "no_article"):
        diff = ImageChops.difference(results[0][v], results[1][v]).getbbox()
        assert diff and diff[1] >= top
    assert results[0]["no_question"].tobytes() == results[1]["no_question"].tobytes()
    return results


def main(pin):
    t = s.begin("panel")
    info = s.read("sources", pin)
    b = s.bind(s.R / "select.py", s.path("sources"), *c.SURFACE)
    data = c.read(s.W / "leads.json", info["projection"])
    private = c.read(s.W / "annotations.json", ANNOTATIONS)
    cases = []
    dropped = []
    rows = []
    assets = {}
    for item, spec in zip(data, private, strict=True):
        i = item["id"]
        assert int(spec[0]) == i
        if len(spec) == 2:
            dropped.append(dict(id=i, reason=spec[1]))
            continue
        _, q1, a, q2, d = spec
        qs = [q1, q2]
        texts, letters, spans = twins(item["text"], qs, [a, d])
        images = pages(letters, qs)
        public = dict(
            id=i,
            rank=item["rank"],
            travel=i in TRAVEL,
            position=i in POSITIONAL,
            questions=[c.digest(q.encode()) for q in qs],
            first_earlier=spans[0] < spans[1],
            letters=len(letters[0]),
            inventory=[p.fingerprint for p in letters],
        )
        cases.append(public)
        for index, question in enumerate(qs):
            for view in s.VIEWS:
                seq = len(rows)
                name = f"{i}-{index}-{view}"
                record = dict(id=name, article=i, question=index, view=view, row=seq)
                if view in s.VISUAL:
                    pic = images[index][view]
                    raw = png(pic)
                    h = c.digest(raw)
                    assert assets.setdefault(h, raw) == raw
                    record.update(source=h, size=list(pic.size))
                else:
                    shown = (
                        texts[int(view == "type_swap")]
                        + "\n\n"
                        + question
                        + "\n\n"
                        + s.TYPED
                    )
                    record.update(typed=shown, source=c.digest(shown.encode()))
                rows.append(record)
    assert not PUBLIC.exists() and len(rows) == len(cases) * 12
    with TemporaryDirectory(dir=s.W) as stage:
        out = Path(stage) / "incoming"
        out.mkdir()
        inputs = c.rows(out / SRC.name, rows)
        with ZipFile(out / SHEETS.name, "x", compression=ZIP_STORED) as z:
            for k, v in sorted(assets.items()):
                z.writestr(k + ".png", v)
        out.rename(PUBLIC)
    s.publish(
        "panel",
        t,
        b,
        sources=pin,
        annotations=ANNOTATIONS,
        files={SRC.name: inputs, SHEETS.name: c.sha(SHEETS)},
        views=list(s.VIEWS),
        articles=len(cases),
        distinct=len(assets),
        turns=len(rows),
        ready=len(cases) >= 24,
        cases=cases,
        excluded=dropped,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
