"""Reuse only authenticated answers to identical photographed requests."""

from time import perf_counter
from zipfile import ZipFile
import sys
import torch

from equisymbol.document_eye import session
from research.document_eye import package
from research.document_eye.study import s as energy
from research.reading_library import desk
from research.reading_evidence import study as u, votes, source, write as prior
from . import study as s, order
from .study import c

STAGE = "write"
LEDGER = "addresses.gz"
INK = "extra.zip"
FILES = (*order.FILES, s.R / "write.py", s.path("order"), *prior.FILES)


def inputs(pin):
    selection = s.read("order", pin)
    assert selection["baseline"] == s.BASELINE
    scores, sealed, release, report = order.audit()
    assert (
        selection["old_votes"] == release["votes"]
        and selection["old_seal"] == report["seal"]
    )
    assert selection["old_write"] == sealed["write"]
    measures, packs, previous, a, b = prior.inputs(
        release["votes"], release["books"], release["reports"]
    )
    assert measures == scores
    orders = s.rows(selection, order.LEDGER)
    older = u.rows(release, prior.LEDGER)
    assert len(orders) == len(older) == 184
    ledger = []
    for i, (q, hist, choice) in enumerate(zip(packs[0], older, orders, strict=True)):
        assert q["i"] == hist["i"] == choice["i"] == i and choice["ink"] == q["ink"]
        ballot = votes.pack(scores, packs[0], i)
        images = {r["page"]: r["rgb"] for r in ballot["rows"]}
        old = ballot["choice"]
        assert all(old[k] == choice["choice"][k] for k in ("read", "first"))
        for view, key in (("normal", "bounded"), ("rotated", "displaced")):
            assert order.decide(ballot["rows"], view) == choice[view]
            assert choice[view]["page"] == choice["choice"][key]
        rows = {}
        for k in s.ARMS:
            j = choice["choice"][k]
            rgb = choice["images"][k]
            assert images[j] == rgb
            if rgb in rows:
                continue
            if rgb in previous[i]:
                record = previous[i][rgb]
                origin = "original"
                if rgb in hist["rows"]:
                    assert dict(saved=True, **record) == hist["rows"][rgb]
            elif rgb in hist["rows"]:
                record = hist["rows"][rgb]
                assert not record["saved"]
                origin = "compare"
                record = dict(item=record["item"], path=record["path"])
            else:
                assert k in ("bounded", "displaced")
                record = None
                origin = "extra"
            rows[rgb] = dict(source=origin, page=j, data=record)
        ledger.append(dict(i=i, ink=q["ink"], rows=rows))
    return selection, packs, ledger, a, b, orders, release


def need(ledger):
    return [
        (slot["i"], item["page"])
        for slot in ledger
        for item in slot["rows"].values()
        if item["source"] == "extra"
    ]


def issue(app, packs, ledger, path):
    todo = set(need(ledger))
    with ZipFile(path, "w") as bank:
        if not todo:
            return
        for vol, group in source.volumes(app.eye, packs):
            for q in group:
                i = q["i"]
                for rgb, call in ledger[i]["rows"].items():
                    j = call["page"]
                    assert vol.identities[j - 1] == rgb
                    if call["source"] != "extra":
                        continue
                    assert call["data"] is None
                    todo.remove((i, j))
                    item = desk.emit(app, vol, q["text"], j, i, bank, False)
                    r = item["record"]
                    assert r["budget"] == 2560 and r["writer"] == "ink"
                    assert (
                        item["source"] == r["view"] == rgb and r["question"] == q["ink"]
                    )
                    call["data"] = dict(item=item, path=f"{i}/{j}/")
        assert not todo


def main(pin, device):
    assert device in ("cuda", "archived")
    gpu = device == "cuda"
    t, bindings = s.begin(STAGE, *FILES, *package.contract(), gpu=gpu)
    _, packs, ledger, *_ = inputs(pin)
    pending = need(ledger)
    print("outstanding", len(pending), flush=True)
    assert bool(pending) == gpu
    measured = details = ready = None
    if gpu:
        assert not torch.cuda.is_initialized()
        torch.set_float32_matmul_precision("highest")
        start = energy.energy()
        wall = perf_counter()
        with session.open_reader(writer=True, pin=packs[1]["reader"]) as app:
            ready = perf_counter() - wall
            details = app.about
            sha = c.install(s.W / INK, lambda out: issue(app, packs, ledger, out))
            measured = energy.measure(start)
    else:
        sha = c.install(s.W / INK, lambda out: issue(None, packs, ledger, out))
    kinds = [v for x in ledger for v in x["rows"].values()]
    extra = [v["data"]["item"]["seconds"] for v in kinds if v["source"] == "extra"]
    assert len(extra) == len(pending)
    s.publish(
        STAGE,
        t,
        bindings,
        order=pin,
        logical=len(ledger) * len(s.ARMS),
        unique=len(kinds),
        new=votes.timing(extra) if pending else dict(n=0),
        model=details,
        load_s=ready,
        measured=measured,
        device=device,
        files={INK: sha, LEDGER: c.rows(s.W / LEDGER, ledger)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
