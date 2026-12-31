"""Full serial replay and a paired comparison on original photographed turns."""

from copy import copy
from time import perf_counter
import sys

from research.direct_reader import verify as earlier, worker
from . import study as s
from .study import c


def normalized(out):
    record = dict(out.record)
    assert record.pop("read_seconds") >= 0
    if record.get("support") is not None:
        record["support"] = dict(record["support"])
        assert record["support"].pop("seconds") >= 0
    data = {k: worker.bytes_hash(v) for k, v in out.files.items()}
    assert record["answer"]["packet"] == data["answer.eqg"]
    return dict(
        record=worker.represent(record),
        files=data,
        action=record["action"],
        previous=bool(record["previous"]),
    )


def read_book(model, network, request):
    from equisymbol import follow_page, mark_sheet

    page, questions = request
    answers = []
    measurements = []
    start = perf_counter()
    book = follow_page.Book(model, network, page)
    init = perf_counter()
    for q in questions:
        try:
            observed = normalized(book.ask(q))
        except ValueError as err:
            book.reset()
            observed = dict(error=str(err), scope="question")
        answers.append(observed)
        measurements.append(perf_counter() - start)
    stored = mark_sheet.retained_bytes(book.session)
    return dict(
        answers=answers, opened=init - start, cumulative=measurements, stored=stored
    )


def four(base, retained):
    from equisymbol import optical_scale, mark_sheet

    lifted = copy(base)
    lifted.system = copy(base.system)
    optical_scale.install(lifted.system)
    return dict(
        original=base,
        lifted=lifted,
        fresh=mark_sheet.Reader(base, retain=False),
        sheet=retained,
    )


def paired(models, requests):
    modes = list(models)
    for sample in range(8):
        # First document in each collection, each font. Type order is fixed
        # by direct_reader.verify.inputs before the camera is installed.
        j = 16 + (sample // 2) * 64 + (sample % 2) * 4 + 2
        page, qs = requests[j]
        assert len(qs) == 2 and all(isinstance(x, bytes) for x in (page, *qs))
        order = modes[sample % 4 :] + modes[: sample % 4]
        for trial, runs in enumerate((order, list(reversed(order)))):
            for k in runs:
                yield dict(
                    sample=sample,
                    trial=trial,
                    model=k,
                    j=j,
                    **read_book(models[k], "cited", requests[j]),
                )
        print("timed", sample + 1, flush=True)


def main(network, receipt, *previous):
    assert receipt == s.V[network]
    t, b = s.begin(
        network, s.R / "replay.py", s.old.path(network + "-verify"), s.old.path(network)
    )
    if network == "cited":
        (pin,) = previous
        prior = s.read("english", pin)
        s.rows(prior)
        b.update(c.pins([s.path("english")]))
    else:
        assert not previous
    record, direct = s.historical(network, receipt)
    (_, requests), indices = earlier.inputs(s.INPUT)
    assert len(requests) == 272 and record["documents"] == len(indices) == 32
    from equisymbol import direct_reader, follow_page, mark_sheet
    import torch

    torch.set_num_threads(1)
    p = perf_counter()
    base = direct_reader.load(
        s.old.path(network), pin=record["index"], reader=follow_page.RELEASES[network]
    )
    fast = mark_sheet.Reader(base)
    load = perf_counter() - p
    outputs = []
    outputs.append(dict(j=0, **read_book(fast, network, requests[0])))
    assert worker.state(fast) == direct["tensors"]
    probe = worker.unknown(fast)
    for j, x in enumerate(requests[1:], 1):
        outputs.append(dict(j=j, **read_book(fast, network, x)))
        if j % 32 == 0:
            print("pages", network, j, round(perf_counter() - p, 2), flush=True)
    matches = sum(
        x == y
        for x, y in zip(
            [a for r in outputs[1:] for a in r["answers"]],
            direct["signals"],
            strict=True,
        )
    )
    tested = list(paired(four(base, fast), requests)) if network == "cited" else []
    assert worker.state(fast) == direct["tensors"] and not torch.cuda.is_initialized()
    file = network + ".jsonl.gz"
    assert not (s.W / file).exists()
    saved = c.rows(s.W / file, outputs + tested)
    assert list(c.consume(s.W / file, saved)) == outputs + tested
    s.finish(
        network,
        t,
        b,
        prior=list(previous),
        source=s.INPUT,
        index=record["index"],
        original=receipt,
        load=load,
        n=len(outputs),
        input_digest=worker.represent([indices, record["source"]]),
        timings=len(tested),
        unknown=probe,
        identical=matches,
        files={file: saved},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
