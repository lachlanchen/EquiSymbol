"""One optical observation per image, shared by the three frozen readers.

The models have identical visual representations up to the trained selection
layers. The image and the query supply all inputs. The writer and the camera
are present once in this comparison. No answer labels are opened here.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import sys
import torch

from equisymbol import evidence as e, open_page as opening
from equisymbol.reading_session import Session
from research.answer_prediction.time import sync
from research.emit_stream_glance import serialize
from research.stream_exam_kit import save_rows, load_rows
from research.reading_transfer import emit as transfer
from research.visual_reading import requests as earlier
from research.stream_legend import sha, read, write
from . import sources as data, thresholds as choice, pictures, fit


OUT = data.PUBLIC / "freeze.json"
BASE = data.PRIVATE / "proposals"
FILES = ("quotes.zip", "records.gz")
ASSEMBLY = "9ac60d012d08a0b7035654ac6e855af4348670c867c86477509d8a8831fff817"
CODE = tuple(
    sorted(
        set(
            (
                *transfer.CODE,
                "equisymbol/open_page.py",
                "equisymbol/evidence.py",
                "equisymbol/reading_session.py",
                "equisymbol/alphabet_attention.py",
                "equisymbol/visual_moments.py",
                "equisymbol/visual_runs.py",
                "equisymbol/visual_runs.cpp",
                "equisymbol/uncertain_page.py",
                "research/visual_evidence/emit.py",
                "research/visual_evidence/thresholds.py",
                "research/visual_reading/requests.py",
                "research/emit_stream_glance.py",
            )
        )
    )
)


def binding(pin):
    receipt = choice.verify(pin)
    if sha(transfer.OUT) != ASSEMBLY:
        raise ValueError("Missing original visual model")
    b = read(transfer.OUT)["bindings"]
    assert b["fits"]["interaction"]["receipt"] == fit.ORIGINAL and b["reuse"]
    assert len(earlier.images()) == 512 and len(earlier.r.inputs(earlier.SOURCE)) == 512
    return dict(
        thresholds=pin,
        assembly=ASSEMBLY,
        retention=earlier.SOURCE,
        pages=earlier.PHOTOS,
        views=receipt["bindings"]["setup"]["views"],
        code={p: sha(p) for p in CODE},
    )


def source_stream(binding):
    previous = earlier.r.inputs(binding["retention"])
    release = pictures.verify(binding["views"])
    population = pictures.eligibility(release["population"])
    selection = load_rows(pictures.BASE / "sources.gz", release["files"]["sources.gz"])
    groups = {}
    for item, image in zip(pictures.inputs(population), selection, strict=True):
        file = image["page"]
        assert item["id"] == image["id"] and file["passage"] == pictures.rawsha(item["passage"].encode())
        key = (item["language"], item["passage"])
        groups.setdefault(key, []).append((item, file["views"]))
    assert len(groups) == release["summary"]["pages"]
    with ZipFile(pictures.BASE / "pages.zip") as z:
        for (lang, p), batch in groups.items():
            views = batch[0][1]
            assert all(v == views for _, v in batch)
            requests = [r for r, _ in batch]
            for tag in pictures.VIEWS:
                raw = z.read(views[tag])
                assert pictures.rawsha(raw) == views[tag]
                yield "dev", lang, tag, p, raw, requests
    # Answerable retention questions have their own protected reference file.
    fonts = {lang: earlier.r.Print(lang) for lang in data.LANG}
    for row, index in zip(previous, earlier.images(), strict=True):
        assert row["id"] == index["id"]
        lang = row["key"][:2]
        p = row["passage"]
        im, _ = fonts[lang].print(p)
        requests = [
            dict(id=row["id"] + "-" + str(i), group=row["id"], language=lang, passage=p, question=q)
            for i, q in enumerate(row["questions"])
        ]
        for tag in pictures.VIEWS:
            raw = earlier.r.encode(im, tag)
            assert pictures.rawsha(raw) == index[tag]
            yield "retention", lang, tag, p, raw, requests


def install(receipt, device, capture):
    parent = read(transfer.OUT)["bindings"]
    model, inventory = transfer.load(parent, "interaction", device)
    session = Session(model, capture=capture)
    assert session.soft and model.inventory() == inventory
    original = fit.parent.learning.backbone(model.context.layer)
    weights = {}
    readers = {}
    pins = receipt["bindings"]["pins"]
    for arm in fit.SYSTEMS:
        if arm == "original":
            layer = model.context.layer
            focus = session.engine.attention
        else:
            layer = fit.read_model(arm, pins[arm], device).layer
            focus = e.EvidenceAttention(layer, capture=capture)
        assert fit.parent.learning.backbone(layer) == original
        assert layer.size() == model.context.layer.size()
        weights[arm] = fit.parent.io.signature(layer)
        readers[arm] = (focus, choice.policies(arm, receipt))
    assert len(set(weights.values())) == 3
    return session, readers, dict(system=inventory, unchanged=original, models=weights)


def proposal(obs, field, focus, rules, put):
    summary = focus(*field, len(obs.question))
    actions = {k: policy.accept(summary) for k, policy in rules.items()}
    assert actions["unconditional"]
    quote = e.extract(obs, summary)
    sampled = put(quote.evidence)
    visible = put(quote.visual)
    projected = quote.spelling()
    return dict(
        scores=asdict(summary),
        accept=actions,
        stop="quoted" if actions["calibrated"] else "no_evidence",
        evidence=sampled,
        working=visible,
        boxes=quote.boxes,
        spelling=projected.text,
        holes=list(projected.holes),
    )


def opening_record(camera, raw):
    try:
        return opening.open_page(camera, raw), None
    except (ValueError, ArithmeticError) as error:
        return None, "camera/" + type(error).__name__


def measure(doc, camera, readers, put):
    name, lang, view, p, raw, requests = doc
    page, failure = opening_record(camera, raw)
    common = dict(
        kind=name,
        language=lang,
        view=view,
        image=pictures.rawsha(raw),
        passage=pictures.rawsha(p.encode()),
        detected=len(page) if page is not None else None,
    )
    for row in requests:
        q = row["question"]
        result = dict(
            **common,
            id=row["id"],
            family=row["group"],
            question=pictures.rawsha(q.encode()),
            failure=failure,
            arms={},
        )
        if page is not None:
            if len(q) + len(page) > data.LIMIT:
                result["failure"] = "width"
            else:
                try:
                    observed = page.observe(q)
                    assert len(observed.question) == len(q)
                    values = observed.positions()
                except (ValueError, ArithmeticError) as error:
                    result["failure"] = "question/" + type(error).__name__
                else:
                    for arm, (focus, rules) in readers.items():
                        try:
                            result["arms"][arm] = proposal(observed, values, focus, rules, put)
                        except (ValueError, ArithmeticError) as error:
                            result["arms"][arm] = {"failure": "model/" + type(error).__name__}
        yield result


def sealed(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("An authenticated joint prediction release is required")
    r = read(OUT)
    if r["bindings"] != binding(r["bindings"]["thresholds"]) or set(r["files"]) != set(FILES):
        raise ValueError("Changed models or source")
    if any(sha(BASE / k) != r["files"][k] for k in FILES):
        raise ValueError("Original predictions changed")
    for name, n in (("dev", 9285), ("retention", 1024)):
        if set(r["counts"][name]) != set(pictures.VIEWS) or set(r["counts"][name].values()) != {n}:
            raise ValueError("Incomplete prediction release")
    return r


@torch.inference_mode()
def main(pin):
    t = perf_counter()
    fit.parent.bounds(20, True)
    if OUT.exists() or BASE.exists():
        raise FileExistsError("Do not overwrite prior predictions")
    b = binding(pin)
    receipt = read(choice.OUT)
    with fit.parent.job(0.72) as owner, TemporaryDirectory(dir=data.PRIVATE) as tmp:
        assert owner.world == 1
        before = fit.parent.energy(owner.gpus)
        session, readers, assets = install(receipt, owner.device, True)
        sync(owner.device)
        ready = perf_counter() - t
        folder = Path(tmp) / "records"
        folder.mkdir()
        records = []
        ids = set()
        seen = set()
        counts = {name: Counter() for name in ("dev", "retention")}
        failed = Counter()
        with ZipFile(folder / "quotes.zip", "x", compression=ZIP_DEFLATED, compresslevel=1) as z:

            def put(strip):
                raw = serialize(strip)
                digest = pictures.rawsha(raw)
                if digest not in seen:
                    seen.add(digest)
                    z.writestr(digest, raw)
                return digest

            for i, doc in enumerate(source_stream(b)):
                for row in measure(doc, session.engine.reader, readers, put):
                    key = (row["kind"], row["view"], row["id"])
                    assert key not in ids
                    ids.add(key)
                    counts[key[0]][key[1]] += 1
                    if row["failure"]:
                        failed[row["failure"]] += 1
                    else:
                        assert set(row["arms"]) == set(fit.SYSTEMS)
                        failed.update(r["failure"] for r in row["arms"].values() if "failure" in r)
                    records.append(row)
                if (i + 1) % 256 == 0:
                    print("visual fields", i + 1, len(records), round(perf_counter() - t, 1), flush=True)
                    assert fit.parent.guard(t)["wall_seconds"] < 7200
        assert len(records) == len(ids) == 20618
        assert all(counts["dev"][v] == 9285 and counts["retention"][v] == 1024 for v in pictures.VIEWS)
        save_rows(folder / "records.gz", records)
        files = {k: sha(folder / k) for k in FILES}
        assert all(
            x == y
            for x, y in zip(records, load_rows(folder / "records.gz", files["records.gz"]), strict=True)
        )
        assert binding(pin) == b
        after = fit.parent.energy(owner.gpus)
        cost = fit.parent.guard(t)
        assert cost["wall_seconds"] < 7200
        folder.rename(BASE)
    write(
        OUT,
        dict(
            bindings=b,
            assets=assets,
            files=files,
            counts=counts,
            failures=failed,
            stored_strips=len(seen),
            ready_seconds=ready,
            before=before,
            after=after,
            cost=cost,
        ),
    )
    print("terminal", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
