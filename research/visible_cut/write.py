"""Issue all replies. No original answer text or grades are used in this phase."""

from time import perf_counter
from pathlib import Path
import sys
from zipfile import ZipFile
from collections import Counter
from research.press_test import cmrc
from .study import s, c, P, R, FORMS, start, finish, input_of


def main(reservation):
    from equisymbol.document_eye import highlight
    from equisymbol.ink_span import camera, eye, interval, context
    from equisymbol.reading_on import quote, lens
    from equisymbol.leaf import release
    from radial.ilm import tokens
    from equisymbol import leaf, camera_intervals

    t, b = start(
        "write",
        R / "write.py",
        s.path("reservation"),
        *[
            Path(m.__file__).resolve().relative_to(Path.cwd())
            for m in (
                highlight,
                camera_intervals,
                leaf,
                interval,
                eye,
                camera,
                context,
                quote,
                lens,
                tokens,
                release,
                highlight.runtime,
                highlight.print_run,
                highlight.reading_edition,
            )
        ],
    )
    roster, docs = s.inputs(reservation)
    t0 = perf_counter()
    f = highlight.restore()
    load = perf_counter() - t0
    responses = []
    stored = set()

    def collect(output):
        with s.archive(roster, "media.zip") as z, ZipFile(output, "w") as w:
            for i, row in enumerate(docs, 1):
                for q in row["questions"]:
                    stream = None
                    for form in FORMS:
                        before = perf_counter()
                        raw = input_of(z, row, form, stream)
                        ready = perf_counter()
                        try:
                            out = f(raw, q["q"])
                        except ValueError as err:
                            msg = dict(
                                error=str(err),
                                complete=False,
                                stop="reject",
                                sha256={},
                                fields={},
                                boxes=[],
                                copy=None,
                            )
                            if form == "typed":
                                stream = s.take(z, row["media"]["glyphs"])
                        else:
                            msg = out.record
                            if form == "typed":
                                stream = out.files["source.eqg"]
                        stop = perf_counter()
                        if msg["complete"]:
                            assert (
                                dict(
                                    (k, s.add(w, stored, v))
                                    for k, v in out.files.items()
                                )
                                == msg["sha256"]
                            )
                        responses.append(
                            dict(
                                id=row["id"],
                                question=q["id"],
                                form=form,
                                record=msg,
                                frame=ready - before,
                                seconds=stop - ready,
                            )
                        )
                if i % 4 == 0:
                    print(i, len(responses), round(c.cost(t)["wall_s"], 1), flush=True)

    files = {
        "outputs.zip": c.install(P / "outputs.zip", collect),
        "answers.gz": c.rows(P / "answers.gz", responses),
    }
    assert len(responses) == 1152 and len(docs) == 96
    finish(
        "write",
        t,
        b,
        reservation=reservation,
        rows=len(responses),
        model=f.stamp,
        statuses=Counter(r["record"]["stop"] for r in responses),
        files=files,
        unique_files=len(stored),
        restore_s=load,
    )


if __name__ == "__main__":
    with cmrc.edition():
        main(*sys.argv[1:])
