"""Reopen the terminal writer as a single user, including real page decomposition."""

from hashlib import sha256
import json
import resource
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

from PIL import Image
import torch

from equisymbol import write_tied as user
from radial.ilm.tokens import vocabulary
from radial.stream_folio import Folio
from research.stream_legend import read, sha, write as publish
from . import capture as c, decision
from .capture import free, src, news

PLAN = "b08001d6d541593c8fce748ae781468a6f130eefed2aafe4bf8229b1158bac08"
REPORT = news.PUBLIC / "interface.json"
OUT = news.LOCAL / "user"
CODE = (user.__file__, c.interface.__file__, __file__)


def panel(bind, release):
    articles = news.inputs(bind["news"])
    labels = read(news.PANEL / "rows.json")
    archive = c.answers(release, c.NEWS)
    used = set()
    for i, (request, meta, stored) in enumerate(zip(articles, labels, archive, strict=True)):
        assert request["id"] == stored["id"]
        key = "news-" + meta["source"]
        if key in used:
            continue
        used.add(key)
        question = c.external.page(request)
        yield key, i, None, request["prompt"], question.limit, question.page.cells.fingerprint, stored
    assert len(used) == 2
    study = free.STUDY
    _, docs, images = free.original.enrollment(study)
    sample = {}
    with ZipFile(study.archive / "pages.zip") as pages:
        for i, (d, im) in enumerate(zip(docs, images, strict=True)):
            assert d["id"] == im["id"]
            key = d["key"]
            if key in sample:
                continue
            suffix = free.phrasing.reading("", d["questions"][0], key[:2])
            sample[key] = (
                i,
                d["id"],
                {
                    v: (None, d["passage"] + suffix) if v == "glyph" else (pages.read(im[v]), suffix)
                    for v in ("glyph", *free.r.VIEWS)
                },
            )
            for v in free.r.VIEWS:
                assert sha256(sample[key][2][v][0]).hexdigest() == im[v]
    assert len(sample) == 4
    count = 0
    for row in c.answers(release, c.CROPS):
        if row["key"] not in sample:
            continue
        i, uid, views = sample[row["key"]]
        if row["id"] != uid or row["slot"] or row["view"] not in views:
            continue
        raw, text = views[row["view"]]
        yield "reading-" + str(i) + "-" + row["view"], i, raw, text, free.CAP, row["ink"], row
        count += 1
    assert count == 12


def verify(report, root, result):
    # Reopen from rendered cells, not a transcription.
    for k, mark in report["files"].items():
        assert sha(root / k) == mark
    for item, original in (
        (report["answer"], result.visual),
        (report["evidence"], result.evidence),
        (report["question"]["original"], result.question.original.visual),
        (report["question"]["working"], result.question.working.visual),
    ):
        assert item["fingerprint"] == original.fingerprint
        if len(original):
            assert Folio.join((root / name).read_bytes() for name in item["frames"]) == original
            assert user.unpack((root / item["ink"]).read_bytes()) == original
    assert report["stop"] == result.reply.stop and report["actions"] == result.reply.trace["events"]
    lifted = 0
    for i, place in enumerate(report["citations"]):
        assert place["emitted"] == result.visual.cells[i].digest
        assert place["observed"] == result.evidence.cells[i].digest
        if place["action"] == "draw":
            assert place["address"] is None
            continue
        assert place["action"] == "lift" and place["field"] == "question"
        pos = place["position"]
        assert place["address"]["position"] == pos
        assert result.question.working.cells[pos] == result.visual.cells[i]
        assert result.question.original.cells[pos] == result.evidence.cells[i]
        lifted += 1
    if report.get("spelling", {}).get("field"):
        ids = user.codes.decode((root / report["spelling"]["field"]).read_bytes()).ids
        assert list(ids) == list(report["spelling"]["tokens"])
    return lifted


def specs(pin, key, cap, parts):
    return ["--sha256", pin, "--output", str(OUT / key), "--maximum", str(cap), *parts]


def picture(original):
    return original.stop, original.visual, original.trace["events"]


def write(model, argv):
    args = user.parser().parse_args(argv)
    t = perf_counter()
    result = user.run(model, args)
    elapsed = perf_counter() - t
    report = read(args.output / "result.json")
    assert report["answer"]["fingerprint"] == result["answer"]["fingerprint"]
    return report, elapsed


def production(pin, key, cap, parts):
    target = "cold-" + key
    argv = specs(pin, target, cap, parts)
    t = perf_counter()
    child = subprocess.run(
        [sys.executable, "-m", "equisymbol.write_tied", *argv], capture_output=True, timeout=300
    )
    if child.returncode:
        (OUT / (key + ".error")).write_bytes(child.stderr)
        raise RuntimeError("See private process record")
    took = perf_counter() - t
    item = read(OUT / target / "result.json")
    info = json.loads(child.stdout)
    assert info["stop"] == item["stop"] and info["count"] == item["answer"]["count"]
    return item, took


def pieces(key, image, text):
    typed = ["--question", text]
    if image is not None:
        src = OUT / (key + ".image")
        src.write_bytes(image)
        typed = ["--question-image", str(src), *typed]
    ids = list(vocabulary().encode(text))
    packed = OUT / (key + ".walsh")
    packed.write_bytes(user.codes.encode(ids))
    return typed, [*typed[:-2], "--question-walsh", str(packed)], ids


def exercise(model, pin, key, ordinal, image, text, cap, original, stored, run_edit):
    typed, code, ids = pieces(key, image, text)
    args = user.parser().parse_args(specs(pin, key, cap, typed))
    q = user.prepare(model, args)["question"]
    # The working field enters the model without any rendering hypothesis.
    reference = model(q, maximum=cap, pictures_only=True)
    result, elapsed = write(model, specs(pin, key, cap, typed + ["--codes"]))
    lifted = verify(result, OUT / key, reference)
    current = q.working.visual
    actual = reference.reply
    if image is not None:
        from io import BytesIO

        x = Image.open(BytesIO(image)).convert("RGBA")
        boxes = free.original.large.boxes(model.prepare(image))
        for i, box in enumerate(boxes):
            assert user.stream.Glyph.from_image(x.crop(box)) == q.original.cells[i]
    else:
        boxes = []
    paths = dict(strip=user.view(("ink", str(OUT / key / result["question"]["working"]["ink"]))))
    if image is None:
        paths["tokens"] = user.view(("tokens", json.dumps(ids)))
        paths["walsh"] = user.view(("walsh", code[-1]))
        paths["glyphs"] = Folio(tuple(g.anonymous() for g in current.cells))
    for variant in paths.values():
        replay = model(variant, maximum=cap, pictures_only=True)
        assert replay.question.working.visual == current and picture(replay.reply) == picture(actual)
    # Replay in a separate process with the real optical path. No source wording in argv.
    other, wall = production(pin, key, cap, code + ["--pictures-only"])
    opens = verify(other, OUT / ("cold-" + key), reference)
    assert opens == lifted and "spelling" not in other
    for folder in [key, "cold-" + key]:
        h = user.History.load(OUT / folder)
        assert h.visual == reference.visual and list(h.events) == actual.trace["boundaries"]["events"]
    split = None
    if run_edit:
        split = intervene(model, pin, key, q, reference)
    batched = stored["reply"]
    comparison = None
    if batched is not None:
        comparison = dict(
            input=original == current.fingerprint,
            output=batched["answer"] == reference.visual.fingerprint,
            stop=batched["stop"] == actual.stop,
            trace=batched["trace"] == actual.trace["events"],
        )
    item = dict(
        case=key,
        ordinal=ordinal,
        source=stored["id"],
        prompt=current.fingerprint,
        boxes=len(boxes),
        paths=list(paths),
        lifted=lifted,
        actions=len(actual.trace["events"]),
        count=len(reference.visual),
        output=reference.visual.fingerprint,
        stop=actual.stop,
        vs_batch=comparison,
        warm_seconds=result["seconds"],
        bundle_seconds=elapsed,
        cold_seconds=wall,
        result=sha(OUT / key / "result.json"),
        separate=sha(OUT / ("cold-" + key) / "result.json"),
        edit=split,
    )
    print(key, "ok", comparison, flush=True)
    return item


def intervene(model, pin, key, q, reference):
    # This synthetic cell probes the interface only. It is never graded.
    raw = Image.new("RGBA", (37, 19), (140, 35, 89, 187))
    raw.putpixel((14, 1), (16, 18, 221, 245))
    icon = OUT / "marker.png"
    raw.save(icon)
    args = user.parser().parse_args(
        specs(
            pin,
            "edited",
            8,
            [
                "--question-ink",
                str(OUT / key / "question-observed.html"),
                "--history",
                str(OUT / key),
                "--through",
                str(min(2, len(reference.reply.trace["boundaries"]["events"]))),
                "--replace",
                "question.0=@" + str(icon),
                "--pictures-only",
            ],
        )
    )
    fields = user.prepare(model, args)
    edited = fields["question"]
    assert edited.original.visual == q.original.visual
    assert edited.working.cells[0] == user.stream.Glyph.from_image(raw).anonymous()
    assert edited.observe_again(0).working.visual == q.original.visual
    altered = model(edited, maximum=8, pictures_only=True, history=fields["history"])
    report = user.run(model, args)
    verify(report, args.output, altered)
    h = user.History.load(args.output)
    assert h == fields["history"].extend(altered.reply)
    return dict(
        prefix=len(fields["history"].events),
        changed=edited.working.visual != q.working.visual,
        original=edited.original.visual.fingerprint,
        restored=True,
        report=sha(args.output / "result.json"),
    )


def main(pin):
    t = perf_counter()
    root = src.bounds(8, False)
    if not pin or pin != sha(decision.PUBLIC) or sha(news.PUBLIC / "interface.md") != PLAN:
        raise ValueError("Require the signed comparison and verification design")
    info = read(decision.PUBLIC)
    assert info["code"] == sha(decision.__file__)
    bind, records = c.closed(info["freeze"])
    assert info["fit"] == bind["tied"] and info["news"] == bind["news"]
    if REPORT.exists():
        raise FileExistsError(REPORT)
    queries = list(panel(bind, records[c.NEW]))
    assert len(queries) == 14 and len({q[0] for q in queries}) == 14
    OUT.mkdir(exist_ok=False)
    expected = bind["weights"]
    args = user.parser().parse_args(specs(expected, "none", 8, []))
    t0 = perf_counter()
    model = user.restore(args)
    loaded = perf_counter() - t0
    assert model.inventory()["writer_weights"] == expected
    row = []
    first = True
    with torch.inference_mode():
        for case in queries:
            scan = case[2] is not None
            row.append(exercise(model, expected, *case, first and scan))
            if scan:
                first = False
    cost = src.receipt(root, t)
    assert cost["swap_bytes"] == 0 and cost["seconds"] < 5400
    cost["cold_peak_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    cost["process_peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    publish(
        REPORT,
        dict(
            protocol=PLAN,
            decision=pin,
            weights=expected,
            roster=info["news"],
            freeze=info["freeze"],
            sources={f.split("/")[-1]: sha(f) for f in CODE},
            seconds_to_restore=loaded,
            model=model.inventory(),
            cases=row,
            cost=cost,
        ),
    )
    print("terminal", sha(REPORT), len(row), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
