"""Compare one packed model with its selected, separately restored components.

Only aggregate results and digests are public. No target text is needed.
"""

from collections import Counter
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import gc
import json
import sys
import torch

from equisymbol import continuation_camera, visual_system as m
from radial.ilm.tokens import Pieces, vocabulary
from radial.stream_folio import Glyph, Folio
from research.visual_reading import emit
from research.glyph_law.inputs import bounds
from research.pooled_reader import index
from research.stream_legend import sha, write
from research.stream_exam_kit import save_rows
from .pack import package
from .select import resolve, PUBLIC, PRIVATE

TRANSLATIONS = "4c61ce2ec03bb45808f4b975d7f05407796172036dd83276a841d10aaf85d967"
SOURCE = "7bf937095d6f9520817ce55997aa9a28ed3a8b2a5a2dfd135cd623a4eacf3a16"
FIT_ORDER = "06a28e20df259905fb2b24bf40d3e7a2035e51c0f047bd2a8ea6884515f927ab"


def inputs(pins):
    study = emit.STUDIES["new"]
    freeze = emit.closed(study, pins["visual-reading/freeze.json"])
    if freeze["bindings"]["cohort"] != SOURCE:
        raise ValueError("Wrong print cohort")
    press, docs, bodies = emit.enrollment(study)
    counts = Counter()
    with ZipFile(study.archive / "pages.zip") as z:
        for d, body in zip(docs, bodies, strict=True):
            key = d["key"]
            if counts[key] >= 8:
                continue
            counts[key] += 1
            assert len(d["questions"]) == 2
            for view in ("glyph", "clean", "jpeg"):
                if view == "glyph":
                    payload = press.stream(d["passage"], key[:2])
                else:
                    payload = z.read(body[view])
                    assert m.digest(payload) == body[view]
                for slot, q in enumerate(d["questions"]):
                    yield (d["id"], view, slot, q, payload)
    assert list(counts.values()) == [8] * 4


def marks():
    m.checked(Path("evidence/stream-v1/glyph-context/positions.json"), FIT_ORDER)
    # Original authenticated training windows in stored order. No validation text.
    rows = list(islice(index.original(), 16))
    assert len(rows) == 16
    return [(p, (0, len(p) // 2, len(p) - 1)) for _, _, _, p in rows]


def prompts():
    w = emit.writers
    ready, _ = w.check("translations", TRANSLATIONS)
    work = ready["translations"]
    assert len(work) == 2048
    return [w.external.page(row) for row in work[:16]]


def attach(q, cfg, files):
    table = (files.optical.path, files.optical.pin) if files.optical else None
    if cfg.scanner == "joint":
        proof = continuation_camera.certificate(files.parent.path, files.parent.pin)
        return continuation_camera.attached(q, proof, (files.camera.path, files.camera.pin), table=table)
    return m.visual_cache.compile_reader(q, *table) if table else q


def selected(cfg, files, dev):
    # Restore the actual, approved pen against its original Shared reader.
    params = (files.parent.path, files.parent.pin, files.writer.path, files.writer.pin)
    if cfg.pen == "guided":
        orig = m.VisualLanguage.load(*params, arm="shared", device=dev)
    elif cfg.pen == "context":
        orig = m.context_writing.ContextWriting.load(*params, device=dev)
    else:
        orig = m.folded_writing.FoldedWriting.load(*params, device=dev)
    drawing = orig.context
    if files.drawing is not None:
        drawing = m.visual_recall.restore(
            orig.context,
            files.drawing.path,
            route=cfg.drawing,
            parent=files.parent.pin,
            checksum=files.drawing.pin,
        )
    # Check the new interval network with the same original compact pen as in training.
    if cfg.spans != "original":
        from .select import BASE, L, STUDENT
        from .pack import File

        doc = json.loads(
            m.checked(
                Path("evidence/stream-v1") / STUDENT / "guided/fit.json",
                BASE[STUDENT + "/guided/fit.json"],
            )
        )
        g = File(L / STUDENT / "guided/writer.safetensors", doc["weights"])
        scorer = m.VisualLanguage.load(
            files.reader.path, files.reader.pin, g.path, g.pin, arm="shared", device=dev
        )
    else:
        scorer = orig
    return attach(scorer, cfg, files), drawing, orig


def restored(combined):
    return combined, combined.context, combined


def run(layers, material):
    reader, painter, writer = layers
    pages, covered, requests = material
    device = reader.context.device
    results = []
    for name, view, slot, q, media in pages:
        scene, out, answers, times = emit.query(reader, q, media, "aligned", device)
        record = {k: v for k, v in out.items() if k not in ("score", "reason")}
        scan = emit.scan_record(scene, media if view != "glyph" else None) if scene is not None else None
        if scan:
            scan.pop("confidence", None)
        result = dict(
            call="read",
            name=name,
            view=view,
            slot=slot,
            result=record,
            scan=scan,
            encoded=[m.digest(emit.serialize(a)) for a in answers],
        )
        results.append(dict(value=result, seconds=times["ns"] * 1e-9))
    start = perf_counter()
    for p, sites in covered:
        typed = writer.prepare(p).working.visual
        assert len(p) == len(typed)
        observed = painter.render(typed, sites)
        if reader is writer and painter is reader.context:
            physical = reader.complete(typed, sites, pictures_only=True)
            assert physical.visual.cells == observed.cells
            assert tuple(physical.filled.cells[j] for j in sites) == observed.cells
        results.append(
            dict(
                value=dict(
                    call="draw", source=typed.fingerprint, sites=list(sites), pixels=observed.fingerprint
                )
            )
        )
    emit.large.time.sync(device)
    middle = perf_counter()
    for case in requests:
        draft = writer.write(
            Folio(tuple(g for g in case.page.positions if isinstance(g, Glyph))),
            maximum=case.limit,
            pictures_only=True,
        )
        results.append(
            dict(
                value=dict(
                    call="write",
                    name=case.uid,
                    stop=draft.reply.stop,
                    n=len(draft.visual),
                    pixels=draft.visual.fingerprint,
                )
            )
        )
    emit.large.time.sync(device)
    return results, dict(
        read=sum(r.get("seconds", 0) for r in results),
        draw=middle - start,
        write=perf_counter() - middle,
    )


def transport(reader, prompt):
    q = Folio(tuple(g for g in prompt.page.positions if isinstance(g, Glyph)))
    sample = "新生的芽在哪里？"
    typed = reader.prepare(sample)
    token = reader.prepare(Pieces.native(vocabulary().encode(sample)))
    assert typed.working.visual == token.working.visual
    drawing = Glyph(3, 3, bytes([10, 17, 25, 255, 0, 0, 0, 0, 5, 200, 16, 255] * 3))
    changed = Glyph(
        3,
        3,
        bytes(
            [11, 17, 25, 255, 0, 0, 0, 0, 5, 200, 16, 255]
            + [10, 17, 25, 255, 0, 0, 0, 0, 5, 200, 16, 255] * 2
        ),
    )
    a, b = (reader.prepare(g, q) for g in (drawing, changed))
    assert a.working.cells[0] == drawing and b.working.cells[0] == changed
    assert a.working.cells[1:] == b.working.cells[1:] == q.cells
    assert a.working.visual.fingerprint != b.working.visual.fingerprint
    c = reader.complete(a, [1], pictures_only=True)
    assert c.spelling is None and c.filled.cells[0] == drawing
    assert c.filled.cells[2:] == q.cells[1:]
    assert reader.prepare(c.filled).working.visual == c.filled
    ans = [reader.write(z, maximum=64, pictures_only=True) for z in (typed, token, typed.working.visual)]
    assert len({(r.visual.fingerprint, r.reply.stop) for r in ans}) == 1
    return dict(
        input=typed.working.visual.fingerprint,
        unencoded=drawing.digest,
        edited=changed.digest,
        again=c.filled.fingerprint,
        output=ans[0].visual.fingerprint,
        stop=ans[0].reply.stop,
        marked=len(ans[0].visual),
    )


def compare(first, second):
    joined = Counter()
    same = Counter()
    for a, b in zip(first, second, strict=True):
        k = a["value"]["call"]
        if k == "read":
            k += "-" + a["value"]["view"]
        joined[k] += 1
        if a["value"] == b["value"]:
            same[k] += 1
    assert joined == {"read-clean": 64, "read-jpeg": 64, "read-glyph": 64, "draw": 16, "write": 16}
    return dict(enrolled=dict(joined), equal=dict(same), passed=same == joined)


def main(stage, pins):
    if stage not in ("reading", "writing") or (stage == "writing") != (
        "folded-writing/decision.json" in pins
    ):
        raise ValueError("Provide the stage-specific evidence")
    if stage == "reading" and "context-writing/decision.json" in pins:
        raise ValueError("Only the original pen for the reader release")
    root = bounds(12, True)
    start = perf_counter()
    out = PUBLIC / (stage + ".json")
    work = PRIVATE / stage
    if out.exists() or work.exists():
        raise FileExistsError(out)
    sources = {
        s: sha(s)
        for s in (
            str(Path(__file__).relative_to(Path.cwd())),
            "equisymbol/visual_system.py",
            "research/one_model/pack.py",
            "research/one_model/select.py",
        )
    }
    cfg, files = resolve(pins)
    material = list(inputs(pins)), marks(), prompts()
    assert len(material[0]) == 192
    dest = work / "model"
    digest = package(dest, cfg, files)
    print("packed", stage, digest, cfg, flush=True)
    with emit.train.job(0.68) as owner:
        assert owner.world == 1
        dev = owner.device
        stats = {}
        rows = []
        inventories = None
        report = {}
        for name in ["reference", "assembled"]:
            torch.cuda.reset_peak_memory_stats(dev)
            t = perf_counter()
            if name == "reference":
                systems = selected(cfg, files, dev)
            else:
                systems = restored(m.VisualSystem.load(dest, digest, device=dev))
                inventories = systems[0].inventory()
            emit.large.time.sync(dev)
            setup = perf_counter() - t
            results, measure = run(systems, material)
            if name == "assembled":
                report = transport(systems[0], material[2][0])
            peak = torch.cuda.max_memory_allocated(dev)
            assert peak < 19 * 1024**3
            stamp = save_rows(work / (name + ".jsonl.gz"), results)
            stats[name] = dict(load=setup, seconds=measure, peak=peak, private=stamp)
            print("ran", name, len(results), stats[name], flush=True)
            rows.append(results)
            del systems
            gc.collect()
            torch.cuda.empty_cache()
        parity = compare(*rows)
        device = torch.cuda.get_device_name(dev)
    assert all(sha(k) == h for k, h in sources.items())
    assert all(sha(PUBLIC.parent / k) == h for k, h in pins.items())
    assert sha(dest / "model.json") == digest
    seconds = perf_counter() - start
    swap = int((root / "memory.swap.peak").read_text())
    assert not swap and seconds < 2700
    write(
        out,
        dict(
            stage=stage,
            pins=pins,
            origin={k: v.pin for k, v in vars(files).items() if v},
            architecture=asdict(cfg),
            code=sources,
            digest=digest,
            files={v.name: dict(bytes=v.stat().st_size, sha256=sha(v)) for v in sorted(dest.iterdir())},
            inventory=inventories,
            checks=parity,
            transport=report,
            performance=stats,
            seconds=seconds,
            cgroup_peak=int((root / "memory.peak").read_text()),
            device=device,
            swap=swap,
        ),
    )
    print("terminal", sha(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:]))
