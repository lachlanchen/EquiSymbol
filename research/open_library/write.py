"""Write every reply before reading any review or gold assignment."""

from collections import Counter
from contextlib import ExitStack
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import sys
from research.glyph_citations import study as prior, write as old
from research.visual_dialogue import common as c, device, prepare, responses
from research.reading_field import study as d
from equisymbol.visual_dialogue import entry_vision as ev, columns
from research.visual_library import ledger
from . import study as s


def run(row, book, proc, net, z, seen, extras, counts):
    turns = []
    for q in row["questions"]:
        start = device.tick()
        observed = []
        request = old.visual(q, proc)
        reply = ev.issue(
            net,
            proc,
            request,
            book,
            name=row["pool"],
            limit=192,
            before_feedback=lambda i, event: observed.append((i, event)),
        )
        elapsed = device.tick() - start
        info, files = reply.export()

        def keep(x, n):
            return dict(limit=n, **responses.archive(z, seen, x))

        title = keep(reply.title, columns.MAX_TITLE)
        words = selected = None
        counts["requests"] += 1
        if reply.words is not None:
            counts["opened"] += 1
            words = keep(reply.words, 192)
            selected = reply.selected.record()
            k = len(selected["actions"])
            assert [i for i, _ in observed] == list(
                range(k + len(reply.words.decisions))
            )
            assert tuple(event for _, event in observed[k:]) == reply.words.decisions
            assert (
                tuple(
                    reply.sheet.table.receive(
                        t.surface.cells[0] if t.surface.cells else None
                    )
                    for _, t in observed[:k]
                )
                == reply.selected.actions
            )
            counts["rows"] += len(reply.selected.packet.ink)
            counts["steps"] += len(observed)
        else:
            assert not observed
        for key, raw in files.items():
            ext = key.rsplit(".", 1)[1]
            h = info["files"][key]
            assert h == c.digest(raw)
            if ext == "eqg" and h in seen:
                continue
            if ext == "png" and h in extras:
                continue
            assert ext in ("eqg", "png")
            let = ZipInfo(h + "." + ext)
            let.compress_type = ZIP_DEFLATED
            z.writestr(let, raw)
            (seen if ext == "eqg" else extras).add(h)
        turns.append(
            dict(
                photo=q["photo"],
                seconds=elapsed,
                live=info,
                title=title,
                sheet=ledger.summary(reply.sheet.table) if reply.sheet else None,
                words=words,
                selected=selected,
                positions=reply.positions,
            )
        )
    print(
        row["pool"],
        row["index"],
        counts["requests"],
        round(sum(t["seconds"] for t in turns), 2),
        flush=True,
    )
    return dict(rank=row["rank"], turns=turns)


def main(data_pin, control):
    start = s.begin("write", True)
    data = prior.read("data", data_pin)
    prior.read("recount", control)
    source = old.read_sources(data)
    assert len(source) == 64 and data["requests"] == 128
    bound = data["bindings"] | s.bind(prior.path("data"), prior.path("recount"))
    gpu = {}
    seen, extras = set(), set()
    counts = Counter()
    output = s.W / "packets.zip"
    with ExitStack() as stack:
        banks = old.banks(stack)
        net, proc = stack.enter_context(d.restore("8b", gpu))
        prepare.address(proc)
        with ZipFile(output, "x") as z:
            saved = [
                run(r, banks[r["pool"]], proc, net, z, seen, extras, counts)
                for r in source
            ]
    assert counts["requests"] == 128
    s.publish(
        "write",
        start,
        bound,
        control=control,
        data=data_pin,
        gpu=gpu,
        packets=len(seen),
        images=len(extras),
        archive=c.sha(output),
        outputs=c.rows(s.W / "answers.jsonl.gz", saved),
        counts=counts,
        response_s=sum(t["seconds"] for r in saved for t in r["turns"]),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
