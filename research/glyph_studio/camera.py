"""Inspect full inline drawings without a language writer."""

import cv2
import torch

from radial.stream_folio import png
from equisymbol.studio_ink import desk
from equisymbol.glyph_studio.illustrated import Studio
from equisymbol.unified_ink import optics
from equisymbol.letter_parts import release
from equisymbol.marked_paragraphs.page import DETECTOR
from . import examples, public, study as s
from .study import c


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    t, b = s.start("camera", s.S / "camera.py")
    assert not torch.cuda.is_available()
    records = []
    files = {}
    empty = []
    # No language checkpoint is loaded. The selection head is never called.
    with desk.session(False) as inner:
        app = Studio(inner, "read-only")
        for lang, i, method, photo, boxes, questions, plain in examples.marks():
            name = lang + "-" + str(i)
            files[name + ".png"] = png(photo)
            doc = app.submit(photo, "read", layout=method)
            examples.typed_check(doc)
            coords = doc.report["candidates"]
            assert (
                len(coords) == 2
                and [doc.report["picture"]["cuts"][j] for j in coords] == boxes
            )
            raw = doc.source.eqr
            packet = public.keep(raw, files, name + "-reading")
            back = app.submit(raw, "read", layout=method)
            assert back.source.eqr == raw and back.report["candidates"] == coords
            proposed = (
                examples.MESSAGES[lang][0]
                .replace("{1}", "\ufffc")
                .replace("{2}", "\ufffc")
            )
            records.append(
                dict(
                    language=lang,
                    order=i,
                    layout=method,
                    source=packet,
                    print=proposed,
                    read=doc.source.text,
                    exact=proposed == doc.source.text,
                    target=0,
                    boxes=boxes,
                    positions=coords,
                    picture=c.digest(files[name + ".png"]),
                )
            )
            if i == 0:
                q = app.submit(plain, "answer", questions[0], layout=method)
                assert not q.reply and q.report["writing"]["stop"] == "no_drawing"
                empty.append(
                    dict(
                        lang=lang,
                        reason=q.report["reason"],
                        original=c.digest(png(plain)),
                    )
                )
        web = public.browsers(app, files, records, [], True)
    assert not torch.cuda.is_initialized() and len(records) == 4 and len(empty) == 2
    s.close(
        "camera",
        t,
        b,
        None,
        files,
        cameras=dict(letters=release.WEIGHT, strokes=optics.NETWORK, detector=DETECTOR),
        writer=False,
        records=records,
        plain=empty,
        web=web,
    )


if __name__ == "__main__":
    main()
