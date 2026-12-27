"""Exchange visual streams between the common eye and the four readers."""

from zipfile import ZipFile
from collections import Counter
from time import perf_counter
import sys
import torch
from radial.ilm.tokens import lexicon
from radial.stream_folio import png
from equisymbol.branches import runtime, forms, network, optics
from equisymbol.ink_span import camera
from research.ink_span import read, panels
from research.branch_reading.release import Archive, cuts
from . import study as a, release as rel
from .study import c, s


@torch.inference_mode()
def shared_scan(models, page, views):
    base = models["transfer"].model
    gray = camera.gray(page)
    try:
        sheet = optics.read_scan(base.optical, gray)
    except optics.Unreadable as exc:
        return {(k, v): runtime.failed(exc) for k in models for v in views}
    marks = optics.project(base.optical, base.language, sheet.vectors)
    plan = network.plan([sheet.widths], "full")
    returned = {}
    for k, reader in models.items():
        for v in views:
            score = network.score(reader.model.language, marks, plan, rel.VIEWS[v])[
                0
            ].cpu()
            returned[k, v] = runtime.outcome(gray, sheet, score, plan.work)
    return returned


def same_eye(models):
    base = models["transfer"].model
    for r in models.values():
        for k, v in base.optical.state_dict().items():
            assert torch.equal(v, r.model.optical.state_dict()[k])
        for k in ("directions", "marker"):
            assert torch.equal(getattr(base.language, k), getattr(r.model.language, k))


def main(*pins):
    t, bound = a.begin("write", a.R / "write.py", *rel.code(), gpu=True)
    fits = rel.fits(pins)
    sources, meta = rel.partition(fits)
    start = s.energy()
    lexicon()
    models = rel.restore(fits)
    same_eye(models)
    books, forms_out = [], []
    qc = Counter()
    cases = Counter()
    checks = Counter()
    stamp = perf_counter()

    def pack(fd):
        with ZipFile(fd, "w") as bundle, ZipFile(
            c.check(panels.PHOTOS, meta["archive"])
        ) as paper:
            z = Archive(bundle)
            for rec in read.sequence(panels.sheets(meta)):
                if rec["view"] != "normal":
                    continue
                photo = panels.photo(paper, rec["source"])
                answers = {}
                for name, reader in models.items():
                    item = reader.quote(photo)
                    answers[name] = item.record
                    assert z.add(item.packet, ".eqg") == item.record["eqg"]
                    assert z.add(item.image, ".png") == item.record["png"]
                    qc["quote/" + name + "/" + item.status] += 1
                books.append(rec | dict(arms=answers))
            assert len(books) == 1100
            print("quotes", len(books), round(perf_counter() - stamp, 2), flush=True)
            for i, (section, row, face) in enumerate(rel.panels(sources)):
                cases[section] += 1
                requested = rel.requested(section)
                pages = {}
                answers = {}
                for form in (
                    ["normal", "reverse"] if "reverse" in requested else ["normal"]
                ):
                    image, _ = forms.print_page(cuts(form, row["fields"]), face)
                    pages[form] = z.add(png(image), ".png")
                    modes = [
                        v for v in requested if (v == "reverse") == (form == "reverse")
                    ]
                    results = shared_scan(models, image, modes)
                    for (name, v), record in results.items():
                        if cases[section] <= 4:
                            isolated = models[name].choices.read(
                                image, hide=rel.VIEWS[v]
                            )
                            assert isolated == record
                            checks[section] += 1
                        answers[name + "_" + v] = z.pack(record)
                        qc[
                            section + "/" + name + "/" + v + "/" + record.record["stop"]
                        ] += 1
                forms_out.append(
                    dict(
                        id=row["id"],
                        doc=row["doc"],
                        section=section,
                        face=face,
                        pages=pages,
                        arms=answers,
                    )
                )
                if (i + 1) % 200 == 0:
                    print("forms", i + 1, round(perf_counter() - stamp, 2), flush=True)

    files = {
        "pictures.zip": c.install(a.W / "pictures.zip", pack),
        "interval.gz": c.rows(a.W / "interval.gz", books),
        "panel.gz": c.rows(a.W / "panel.gz", forms_out),
    }
    assert sum(qc.values()) == rel.count(a.read("roster", sources["logic"])["testing"])
    a.emit(
        "write",
        t,
        bound,
        pins=pins,
        sources=sources,
        status=qc,
        forms=cases,
        interval=len(books),
        files=files,
        responses=sum(qc.values()),
        isolated=checks,
        board=s.measure(start),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
