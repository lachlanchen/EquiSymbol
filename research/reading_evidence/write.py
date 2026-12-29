"""Restore all matching prior calls and issue only previously unasked ones."""

from time import perf_counter
from zipfile import ZipFile
import sys
import torch

from equisymbol.document_eye import session
from research.document_eye import package
from research.document_eye.study import s
from research.reading_library import desk
from research.reading_paths import write as books
from research.long_documents import write as reports
from . import source, study as u, votes
from .study import c, p, d

STAGE = "write"
LEDGER = "requests.gz"
INK = "new.zip"
FILES = (
    u.R / "write.py",
    u.path("votes"),
    p.path("write"),
    d.path("write"),
    d.R / "write.py",
    *votes.FILES,
)


def inputs(pin, source_a, source_b):
    measure = u.read("votes", pin)
    packets = source.intake(measure["book"], measure["document"])
    a = p.read("write", source_a)
    b = d.read("write", source_b)
    assert a["rank"] == measure["book"] and b["rank"] == measure["document"]
    old = p.rows(a, books.LEDGER)
    assert len(old) == 72
    prior = {}
    for x, entry in zip(old, packets[0][:72], strict=True):
        assert x["i"] == entry["i"] and x["ink"] == entry["ink"]
        prior[x["i"]] = x["physical"]
    rev = {(x["group"], x["row"]): x for x in packets[0][72:]}
    for g in range(64):
        with ZipFile(d.file(b, reports.name(g))) as bank:
            batch = reports.read(bank, b["bindings"], b["rank"], g)
            for card in batch["cards"]:
                entry = rev[g, card["row"]]
                prior[entry["i"]] = {
                    rgb: dict(item=a, path=f'{entry["row"]}/{a["page"]}/')
                    for rgb, a in card["pixels"].items()
                }
    assert sorted(prior) == list(range(184))
    return measure, packets, prior, a, b


def collect(out, model, measure, packets, prior, ledger):
    with ZipFile(out, "w") as bank:
        for vol, group in source.volumes(model.eye, packets):
            for entry in group:
                i = entry["i"]
                assert i == len(ledger)
                packet = votes.pack(measure, packets[0], i)
                images = {r["page"]: r["rgb"] for r in packet["rows"]}
                assert all(vol.identities[j - 1] == rgb for j, rgb in images.items())
                rows = {}
                for arm in u.ARMS:
                    address = packet["choice"][arm]
                    rgb = images[address]
                    if rgb in rows:
                        continue
                    if rgb in prior[i]:
                        content = prior[i][rgb]
                        saved = True
                    else:
                        assert arm != "first"
                        answer = desk.emit(
                            model, vol, entry["text"], address, i, bank, False
                        )
                        content = dict(item=answer, path=f"{i}/{address}/")
                        saved = False
                    r = content["item"]
                    assert (
                        r["record"]["question"] == entry["ink"]
                        and r["source"] == r["record"]["view"] == rgb
                    )
                    assert (
                        r["record"]["budget"] == 2560 and r["record"]["writer"] == "ink"
                    )
                    rows[rgb] = dict(saved=saved, **content)
                ledger.append(dict(i=i, rows=rows))
                if i % 8 == 0:
                    print("issued", len(ledger), flush=True)


def main(pin, book_pin, pdf_pin):
    t, b = u.begin(STAGE, *FILES, *package.contract(), gpu=True)
    measure, packets, prior, _, _ = inputs(pin, book_pin, pdf_pin)
    assert not torch.cuda.is_initialized()
    torch.set_float32_matmul_precision("highest")
    energy = s.energy()
    start = perf_counter()
    ledger = []
    with session.open_reader(writer=True, pin=packets[1]["reader"]) as app:
        ready = perf_counter()
        model = app.about
        data = c.install(
            u.W / INK, lambda out: collect(out, app, measure, packets, prior, ledger)
        )
        measured = s.measure(energy)
    assert len(ledger) == 184
    files = {INK: data, LEDGER: c.rows(u.W / LEDGER, ledger)}
    all_calls = [v for x in ledger for v in x["rows"].values()]
    new = [v["item"]["seconds"] for v in all_calls if not v["saved"]]
    u.publish(
        STAGE,
        t,
        b,
        votes=pin,
        books=book_pin,
        reports=pdf_pin,
        load_s=ready - start,
        files=files,
        logical=len(ledger) * 4,
        actual=len(all_calls),
        reused=len(all_calls) - len(new),
        new=votes.timing(new) if new else dict(n=0),
        model=model,
        measured=measured,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
