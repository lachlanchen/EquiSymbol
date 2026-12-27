"""Separate the assessment labels from every call and retain all returned bytes."""

from time import perf_counter
import sys
from collections import Counter
from zipfile import ZipFile

from equisymbol.branches import forms
from equisymbol.united import layout
from radial.stream_folio import png
from radial.ilm.tokens import lexicon
from research.ink_span import panels, read, weights
from . import release as rel
from . import study as u
from .study import c, s


def main(mix, transfer):
    t, bound = u.begin("write", u.R / "write.py", *rel.code(), gpu=True)
    states = rel.endpoints(mix, transfer)
    meta, roster = rel.photos()
    source = panels.sheets(meta)
    data = rel.release.questions(roster)
    assert len(source) == 275 and len(data) == 1819
    intervals, options = [], []
    routing = Counter()
    statuses = Counter()
    start = s.energy()
    lexicon()
    models = {key: rel.restore(key, states) for key in u.ARMS}
    for net in models.values():
        assert (
            net.model is net.choices.model
            and weights.footprint(net.model)["saved"] == 85836590
        )
    tic = perf_counter()

    def pack(fd):
        with ZipFile(fd, "w") as bundle, ZipFile(
            c.check(panels.PHOTOS, meta["archive"])
        ) as photo:
            z = rel.release.Archive(bundle)
            for i, row in enumerate(read.sequence(source)):
                page = panels.photo(photo, row["source"])
                route = layout(page)
                routing["interval/" + route] += 1
                results = {}
                for key, model in models.items():
                    res = model.quote(page)
                    rec = res.record
                    assert rec["png"] == z.add(res.image, ".png")
                    assert rec["eqg"] == z.add(res.packet, ".eqg")
                    statuses[key + "/interval/" + res.status] += 1
                    results[key] = rec
                intervals.append(row | dict(arms=results, route=route))
                if (i + 1) % 250 == 0:
                    print("interval", i + 1, round(perf_counter() - tic, 2), flush=True)
            for i, row in enumerate(data):
                for face in (0, 1):
                    page, _ = forms.print_page(row["fields"], face)
                    route = layout(page)
                    routing["panel/" + route] += 1
                    results = {}
                    for key, model in models.items():
                        for control, mask in rel.CONTROLS.items():
                            res = model.choose(page, hide=mask)
                            statuses[key + "/panel/" + control + "/" + res.status] += 1
                            results[key + "_" + control] = res.record | dict(
                                packet=z.add(res.packet, ".eqg"),
                                answer=z.add(res.image, ".png"),
                            )
                    options.append(
                        dict(
                            id=row["id"],
                            doc=row["doc"],
                            genre=row["genre"],
                            face=face,
                            page=z.add(png(page), ".png"),
                            arms=results,
                            route=route,
                        )
                    )
                if (i + 1) % 80 == 0:
                    print("panel", i + 1, round(perf_counter() - tic, 2), flush=True)

    files = {
        "pictures.zip": c.install(u.W / "pictures.zip", pack),
        "interval.gz": c.rows(u.W / "interval.gz", intervals),
        "panel.gz": c.rows(u.W / "panel.gz", options),
    }
    info = dict(
        mix=mix,
        transfer=transfer,
        roster=rel.metadata(),
        option_source=roster,
        requests=dict(interval=len(intervals), panel=len(options)),
        responses=sum(statuses.values()),
        status=statuses,
        files=files,
        routing=routing,
    )
    rel.check_files(info)
    u.emit("write", t, bound, **info, board=s.measure(start))


if __name__ == "__main__":
    main(*sys.argv[1:])
