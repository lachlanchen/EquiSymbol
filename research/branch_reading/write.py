"""Collect every decision in both prints. Do not load test indices."""

from time import perf_counter
from zipfile import ZipFile
import sys

from radial.stream_folio import png
from equisymbol.branches import forms
from . import study as b, release
from .study import s, c


def main(shared, full):
    t, bound = b.begin(
        "write",
        b.path("shared"),
        b.path("full"),
        b.path("course"),
        b.path("roster"),
        b.R / "write.py",
        *release.code(),
        gpu=True,
    )
    a, _ = release.same(shared, full)
    course = b.read("course", a["course"])
    roster = course["roster"]
    data = release.questions(roster)
    panels = []
    energy = s.energy()
    readers = release.models(shared, full)
    begin = perf_counter()

    def collect(fd):
        with ZipFile(fd, "w") as z:
            archive = release.Archive(z)
            for i, r in enumerate(data):
                for face in range(2):
                    page, _ = forms.print_page(r["fields"], face)
                    back, _ = forms.print_page(
                        release.cuts("reverse", r["fields"]), face
                    )
                    arms = {}
                    for mode in release.ARMS:
                        target = readers.get(mode, readers["shared"])
                        out = target.read(
                            back if mode == "reverse" else page,
                            hide=release.RESTRICT.get(mode, "none"),
                        )
                        arms[mode] = archive.pack(out)
                    panels.append(
                        dict(
                            id=r["id"],
                            doc=r["doc"],
                            genre=r["genre"],
                            face=face,
                            page=archive.add(png(page), ".png"),
                            reverse=archive.add(png(back), ".png"),
                            arms=arms,
                        )
                    )
                if (i + 1) % 80 == 0:
                    print(
                        "read",
                        i + 1,
                        "of",
                        len(data),
                        round(perf_counter() - begin, 2),
                        flush=True,
                    )

    files = {
        "pictures.zip": c.install(b.W / "pictures.zip", collect),
        "predictions.gz": c.rows(b.W / "predictions.gz", panels),
    }
    assert len(panels) == 2 * len(data)
    b.emit(
        "write",
        t,
        bound,
        shared=shared,
        full=full,
        course=a["course"],
        roster=roster,
        files=files,
        board=s.measure(energy),
        views=len(panels),
        replies=len(panels) * len(release.ARMS),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
