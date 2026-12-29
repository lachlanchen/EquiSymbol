"""Frozen eight-byte visual patch control on exactly the same page sequence."""

from time import perf_counter
from base64 import b64encode
from zipfile import ZipFile
import sys
import torch
import numpy as np
from equisymbol import open_volume as old
from equisymbol.language import open_model
from equisymbol.document_eye import pages
from equisymbol.visual_dialogue import page_search as patch, print_run
from research.document_eye.study import s
from . import study as b, search
from .study import c

INDEX = "patch-index.npz"
SCORES = "patch-scores.npz"
ROWS = "patch-records.gz"


def render(binary):
    im = print_run.proof(pages.printed(binary), width=1024, margin=0, leading=4)[0]
    return pages.matte(im)


def files():
    return [
        b.R / "search.py",
        b.R / "patch.py",
        b.path("search"),
        b.path("roster"),
        b.S / "pages.py",
        "equisymbol/open_volume.py",
        "equisymbol/visual_trace.py",
        "equisymbol/language.py",
        "equisymbol/visual_dialogue/page_search.py",
        "equisymbol/visual_dialogue/prompt.py",
        "equisymbol/visual_dialogue/print_run.py",
        "radial/stream_folio.py",
        old.PATH,
    ]


@torch.inference_mode()
def rank_all(base, net, roster, units, docs, queries):
    order = sorted(units, key=lambda u: u["page"])
    codes = []
    prep = []
    with ZipFile(b.file(roster, b.PHOTOS)) as album:
        for j, u in enumerate(order):
            img = b.pixel(album, u)
            t = search.now()
            page = pages.photo(img)
            h, shape = old._hidden(base, page, patch.BOOK)
            codes.append(net.encode(h))
            stop = search.now()
            assert pages.identity(page) == docs[j]["identity"]
            prep.append(dict(page=j, source=u["sha"], shape=shape, seconds=stop - t))
            if (j + 1) % 64 == 0:
                print(j + 1, "indexed", flush=True)
    sizes = np.array([len(x) for x in codes], "<u4")
    stored = torch.cat(codes).cpu().numpy()
    assert stored.shape == (int(sizes.sum()), 8) and stored.dtype == np.uint8
    answers = []
    questions = []
    for i, u in enumerate(units):
        t = search.now()
        question = render(u["binary"])
        raw, shape = old._hidden(base, question, patch.REQUEST)
        q = net(raw)
        mid = search.now()
        r = patch.solve(q, codes)
        end = search.now()
        assert pages.identity(question) == queries[i]["identity"]
        assert len(r.scores) == len(units)
        answers.append(r.scores)
        questions.append(
            dict(
                index=i,
                question=u["ink"],
                signal=b64encode(q.float().cpu().contiguous().numpy().tobytes()).decode(
                    "ascii"
                ),
                shape=shape,
                seconds=end - t,
                encode_s=mid - t,
                search_s=end - mid,
                path=r.path,
            )
        )
        if (i + 1) % 64 == 0:
            print(i + 1, "questions", flush=True)
    return stored, sizes, prep, questions, np.asarray(answers, "<i8")


def main(pin):
    tick, bound = b.start("patch", *files(), gpu=True)
    assert not torch.cuda.is_initialized()
    parent = b.read("search", pin)
    roster, units = b.collection(parent["roster"])
    docs = list(b.rows(parent, search.IMAGES))
    queries = list(b.rows(parent, search.QUERIES))
    model = c.check(old.PATH, old.WEIGHT).read_bytes()
    energy = s.energy()
    start = perf_counter()
    with open_model() as language:
        app = language._writers.app
        with app._gate.turn():
            base = app._gate.base
            net = patch.Alphabet.restore(model, base.net.device)
            load = search.now() - start
            stored, sizes, prep, questions, scores = rank_all(
                base, net, roster, units, docs, queries
            )
        about = language.about
        measure = s.measure(energy)
    assert len(prep) == len(questions) == len(queries) == len(docs) == b.N
    blobs = {
        INDEX: search.save_arrays(INDEX, codes=stored, lengths=sizes),
        SCORES: search.save_arrays(SCORES, patch=scores),
        ROWS: c.rows(
            b.W / ROWS,
            [dict(photo=a, query=bq) for a, bq in zip(prep, questions, strict=True)],
        ),
    }
    b.publish(
        "patch",
        tick,
        bound,
        files=blobs,
        reader=pin,
        roster=parent["roster"],
        revision=about["revision"],
        backbone=about["backbone"],
        alphabet=old.WEIGHT,
        index_bytes=stored.nbytes + sizes.nbytes,
        load_s=load,
        measured=measure,
        photo_time=search.summary(prep),
        question_time=search.summary(questions),
        search_time=search.summary(questions, "search_s"),
        queries=len(questions),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
