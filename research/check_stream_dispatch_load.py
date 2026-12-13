"""Exercise the first fitting question under each target route, with and without labels."""

from __future__ import annotations
from time import perf_counter
import sys
from hashlib import sha256
import torch

from radial.stream_shared_editor import SharedEditor
from radial.stream_excerpt_reader import NATIVE, ASSISTANT
from radial.stream_unified import Model
from research import train_stream_dispatch as fitted
from research.stream_legend import sha, write

OUT = fitted.OUT / "load.json"


@torch.inference_mode()
def main(pin):
    t = perf_counter()
    cg = fitted.cpu()
    fitted.verified(pin)
    assert not OUT.exists()
    examples = {}
    for _, question, task in fitted.rows():
        examples.setdefault(fitted.CODES[task], question)
        if len(examples) == 3:
            break
    assert len(examples) == 3
    mark = perf_counter()
    agent, card = Model.load(ASSISTANT, device="cpu", expected=NATIVE)
    try:
        base = perf_counter() - mark
        clock = perf_counter()
        engine = SharedEditor.attach(agent, card, pin)
        attach = perf_counter() - clock
        print("model", engine.sizes(), flush=True)
        stats = []
        for k, q in sorted(examples.items()):
            folio = agent.joint.alphabet.spelling.render(q.encode())
            source = folio.strip_labels()
            mark = perf_counter()
            choice, member = engine.choose(source)
            request = agent.see(q)
            other = agent.see(source)
            assert choice == engine.choose(request.query.folio)[0] == engine.choose(other.query.folio)[0]
            timing = perf_counter() - mark
            mark = perf_counter()
            answer = engine.answer(request)
            answer_time = perf_counter() - mark
            mark = perf_counter()
            restored = engine.answer(other)
            second = perf_counter() - mark
            baseline = member.answer(request)
            assert restored.choice == choice == answer.choice
            assert answer.visual == restored.visual == baseline.visual
            assert answer.answer.trace() == baseline.answer.trace() == restored.answer.trace()
            assert (
                answer.visit.title.trace()
                == baseline.visit.title.trace()
                == restored.visit.title.trace()
            )
            r = dict(
                question=sha256(q.encode()).hexdigest(),
                target=fitted.ARMS[k],
                gate=answer.trace()["dispatch"],
                title_stop=answer.visit.title.result.stop,
                stop=answer.answer.result.stop,
                response=answer.visual.fingerprint,
                count=len(answer.visual),
                images=len(answer.answer.result.addresses),
                typed_s=answer_time,
                anonymous_s=second,
                prepare_s=timing,
            )
            stats.append(r)
            print(r["target"], choice.arm, r["count"], r["images"], r["stop"], flush=True)
        write(
            OUT,
            dict(
                backbone=NATIVE,
                fit=pin,
                packages=engine.sizes(),
                base_s=base,
                attach_s=attach,
                examples=stats,
                cost=fitted.receipt(cg, t),
                bindings={
                    k: sha(k)
                    for k in ("radial/stream_shared_editor.py", "research/check_stream_dispatch_load.py")
                },
            ),
        )
        print("checked", sha(OUT), flush=True)
    finally:
        agent.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
