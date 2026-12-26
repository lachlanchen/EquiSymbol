"""Consumer for a closed public checkout. Only public inputs, no research shelf."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import resource
import sys

import torch
from equisymbol.language import open_model, Source, see, Pieces
from radial.ilm.tokens import vocabulary
from radial.stream_folio import png


def read(image, text, old_stream, root):
    clock = perf_counter()
    cases = []
    root.mkdir(mode=0o700)
    with open_model() as model:
        ready = perf_counter()
        props = model.about
        assert props["shelf"] is False

        def turn(name, q, **kwargs):
            start = perf_counter()
            reply = model.ask(q, **kwargs)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            where = root / name
            reply.save(where)
            assert all(
                sha256((where / k).read_bytes()).hexdigest() == h
                for k, h in reply.report["files"].items()
            )
            if reply.eqg is not None:
                assert reply.glyphs == see(where / "answer.eqg").glyphs
                if reply.ids is not None and reply.ids:
                    assert Pieces.native(reply.ids).text == reply.text
            qfiles = Source.open(where / "source/question").files
            cases.append(
                dict(
                    name=name,
                    seconds=elapsed,
                    stop=reply.stop,
                    complete=reply.report.get("complete", False),
                    text=reply.text,
                    ordered=len(reply.glyphs) if reply.eqg is not None else None,
                    packet=sha256(reply.eqg).hexdigest()
                    if reply.eqg is not None
                    else None,
                    request={k: sha256(v).hexdigest() for k, v in qfiles.items()},
                )
            )
            print(name, reply.stop, cases[-1]["packet"], round(elapsed, 3), flush=True)
            return reply

        started = perf_counter()
        seen = model.see(image)
        seen.save(root / "paper")
        store = perf_counter() - started
        page = Source.open(root / "paper")
        assert page == seen
        encoded = Pieces.native(vocabulary().encode(text))
        photograph = png(see(text).image)
        assert model.see(text) == model.see(encoded)
        for kind, question in (
            ("text", text),
            ("ids", encoded),
            ("glyphs", old_stream),
            ("photo", photograph),
        ):
            turn(kind, question, page=page, arm="ink", limit=32)
        turn(
            "boats",
            "How many 12-seat boats are needed for 144 passengers? Answer with just the number.",
            limit=48,
        )
        turn(
            "translation",
            "将这句英文译成中文，只写译文：The last bus leaves at 8:40 p.m. on Friday.",
            limit=96,
        )
        title = turn(
            "illustration",
            "请依次展示“馬”的甲骨文和金文原图，再用中文简短说明区别。",
            reference=True,
            limit=128,
        )
        if title.eqg is not None and len(title.glyphs) > 0:
            again = turn(
                "reread",
                "What animal does the passage describe? Give only its name in English.",
                page=title,
                limit=64,
            )
            assert again.files["source/page/glyphs.eqg"] == title.eqg
        drawings = title.files.get("drawings.eqg")
        if drawings:
            turn(
                "drawings",
                "Which animal is shown by these historical drawings? Give only its name in English.",
                page=drawings,
                limit=64,
            )
            assert see(drawings) == Source.open(root / "drawings/source/page")
        turn(
            "automatic",
            "What is the opposite of north? Give only the direction.",
            reference="auto",
            limit=48,
        )

        peak = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
    # Verify the origin of every project module used for inference.
    local = {}
    for name, m in tuple(sys.modules.items()):
        if name.split(".")[0] not in (
            "equisymbol",
            "radial",
            "research",
        ) or not getattr(m, "__file__", None):
            continue
        p = Path(m.__file__).resolve().relative_to(Path.cwd().resolve())
        local[str(p)] = sha256(p.read_bytes()).hexdigest()
    return dict(
        about=props,
        cases=cases,
        prepare_s=store,
        load_s=ready - clock,
        elapsed_s=perf_counter() - clock,
        project=local,
        peak=peak,
        reserved=reserved,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        threads=len(os.sched_getaffinity(0)),
    )
