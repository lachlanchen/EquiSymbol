"""No text or answer joins. A reader receives the original request and the corresponding visual streams."""

from collections import Counter
from time import perf_counter_ns as clock
from zipfile import ZipFile
import sys
import torch
from equisymbol.day.desk import Desk
from equisymbol import draft_reader as eye, reading_switch as sw
from research.reading_switch import emit as original
from . import study as s
from .study import c


def obtain(r, raw):
    return raw[r["q"]] if r["screen"] else r["q"], raw[r["page"]]


@torch.inference_mode()
def run(model, method, q, p, q_read, p_read):
    if method not in s.TYPES:
        return model.ask(q, p, arm=method)
    missing = any(not x or not x["text"].strip() for x in (q_read, p_read))
    if missing:
        if method == "marks":
            return sw.Reading(
                sw.Reply("general", "rejected", None), None, "no_draft", None
            )
        return sw.Reading(model.ask(q, p, arm="general").reply, None, "fallback", None)
    name = "marks" if method == "marks" else "both"
    answer = eye.answer(
        model.companion,
        name,
        sw.observe(q),
        sw.observe(p),
        q_read["text"],
        p_read["text"],
    )
    return sw.Reading(answer, None, method, None)


def main(kind, pin):
    assert kind in ("2b", "8b") and torch.cuda.device_count() == 1
    parent = s.read("2b", pin) if kind == "8b" else None
    ink = parent["camera"] if parent is not None else pin
    camera, cases = s.saved("ink", ink)
    assert camera["media"] == s.MEDIA
    t, b = s.begin(
        kind,
        s.file("ink"),
        *([s.file("2b")] if parent else []),
        s.CODE,
        s.ROOT / "emit.py",
        "equisymbol/day/desk.py",
        "equisymbol/ink_choice.py",
        "equisymbol/page_auto.py",
        "research/reading_field/fetch.py",
        *original.assets(),
    )
    media, raw = s.cases()
    captures = {(row["index"], row["field"]): row for row in cases}
    assert len(captures) == len(cases)
    for i, field, h in s.assign(media):
        assert captures[i, field]["source"] == h
    torch.cuda.reset_peak_memory_stats()
    started = clock()
    desk = Desk.load(kind)
    restore = clock() - started
    print(kind, "ready", round(restore / 1e9, 2), "s", flush=True)
    keys = set()
    saved = []
    durations = Counter()
    with ZipFile(s.streams(kind), "x") as z:
        for i, method, j in s.jobs(media, kind):
            q, p = obtain(media[i], raw)
            q_read = p_read = None
            if method in s.TYPES:
                q_read = captures[i, "q"]["draft"]
                p_read = captures[j, "page"]["draft"]
            torch.cuda.synchronize()
            t0 = clock()
            answer = run(desk.core, method, q, p, q_read, p_read)
            record = answer.record()
            torch.cuda.synchronize()
            ns = clock() - t0
            durations[method] += ns
            original.packet(z, keys, answer)
            saved.append(
                dict(
                    index=i,
                    draft_page=j,
                    method=method,
                    question=c.digest(q),
                    page=c.digest(p),
                    ns=ns,
                    **record,
                )
            )
            if len(saved) % 40 == 0:
                print(
                    kind, len(saved), i, torch.cuda.max_memory_allocated(), flush=True
                )
                assert (
                    z.fp.tell() < 500 << 20
                    and torch.cuda.max_memory_allocated() < 22.6 * (1 << 30)
                )
    assert len(saved) == (1480 if kind == "8b" else 696)
    assert torch.cuda.max_memory_allocated() < 22.6 * (1 << 30)
    s.end(
        kind,
        t,
        b,
        camera=ink,
        parent=pin,
        model=desk.about(),
        n=len(saved),
        keys=len(keys),
        records=c.rows(s.lines(kind), saved),
        streams=c.sha(s.streams(kind)),
        restore_ns=restore,
        request_ns=durations,
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        board=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
