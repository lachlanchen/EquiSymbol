"""Drive the same search and wide reader used for a newly supplied PDF."""

from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys
import torch
from equisymbol.document_eye import library, open_pdf, pages, room
from research.document_eye import package
from research.document_eye.study import s
from research.reading_paths.write import COMPANION
from research.reading_library.write import CORE
from . import study as u
from .study import c, d

STAGE = "trial"


def barrier():
    torch.cuda.synchronize()
    return perf_counter()


def peak():
    return dict(
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
    )


def message(user, q, source, out):
    t = barrier()
    answer = user.net.ask(q["text"], page=source, mode="wide")
    dt = barrier() - t
    written = answer.record["written"]["wide"].copy()
    hashes = {}
    for k in CORE:
        data = answer.files["wide-" + k]
        assert written["files"][k] == c.digest(data)
        out.writestr(ZipInfo(f'{q["row"]}/{k}'), data)
        hashes[k] = c.digest(data)
    written["files"] = hashes
    assert written["budget"] == 2560 and written["question"] == q["ink"]
    assert written["view"] == pages.identity(source)
    return dict(seconds=dt, record=written)


def document(user, entry, data, bank):
    pair = entry["questions"]
    assert 1 <= len(pair) <= 2
    out = []
    for t, q in enumerate((pair[0], pair[-1])):
        # Keep at most the preceding document. A new digest forces a full pass.
        user.clear(retain_pdf=True)
        a = {}
        start = barrier()
        frame, address = user.uploaded.choose(user.net.eye, data, q["text"], audit=a)
        elapsed = barrier() - start
        request = dict(row=q["row"], seconds=elapsed, address=address, audit=a)
        if not t:
            first = frame
        out.append(request)
    # Use the explicit input route. No index survives an explicit selection.
    user.clear()
    assert user.uploaded.cached is None
    n = out[0]["address"]["number"]
    start = barrier()
    image, address = user._choose(pair[0]["text"], data, {"page": n})
    elapsed = barrier() - start
    assert user.uploaded.cached is None
    direct = dict(
        seconds=elapsed,
        address=address,
        equal=pages.identity(first) == pages.identity(image),
    )
    r = dict(group=entry["group"], requests=out, direct=direct)
    if entry["group"] < 8:
        r["message"] = message(user, pair[0], first, bank)
    return r


def documents(file, user, roster, records):
    start = barrier()
    with ZipFile(file, "w") as bank:
        for i, e in enumerate(roster):
            row = document(user, e, library.source(d.document(e)), bank)
            records.append(row)
            print("pdf", i + 1, e["count"], round(barrier() - start, 1), flush=True)


def compare(user):
    doc = c.check(u.PAPER, u.ARTICLE).read_bytes()
    results = []
    for r in range(3):
        for arm in u.ARMS if r % 2 == 0 else u.ARMS[::-1]:
            user.clear()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            audit = {}
            tick = barrier()
            image = user.net.eye.question(u.PROBE).picture
            chosen, answer, tables = open_pdf.search(
                user.uploaded.encoder, image, doc, serial=arm == "serial", audit=audit
            )
            dt = barrier() - tick
            assert (
                answer["count"] == 16
                and answer["pdf"] == u.ARTICLE
                and pages.identity(chosen) == answer["rgb"]
            )
            results.append(
                dict(
                    round=r,
                    arm=arm,
                    seconds=dt,
                    peak=peak(),
                    address=answer,
                    audit=audit,
                )
            )
            print("paper", r, arm, round(dt, 3), flush=True)
            del chosen, tables
    return results


def main(pin):
    t, b = u.begin(
        STAGE,
        *COMPANION,
        *package.contract(),
        *(
            u.S / k
            for k in (
                "library.py",
                "embedding.py",
                "routes.py",
                "conversation.py",
                "open_pdf.py",
                "loan.py",
                "books.py",
                "room.py",
            )
        ),
        gpu=True,
    )
    roster, _, _, _, release, _ = u.upstream(pin)
    assert not torch.cuda.is_initialized()
    torch.set_float32_matmul_precision("highest")
    start = s.energy()
    first = perf_counter()
    records = []
    with room.opened(search_pdf=True) as user:
        about = user.net.about
        ready = barrier()
        assert (
            about["eye"] == release["model"]["eye"]
            and about["writer"] == release["model"]["writer"]
        )
        assert user.uploaded.cached is None and torch.cuda.device_count() == 1
        base = torch.cuda.memory_allocated()
        data = c.install(
            u.W / u.DECISIONS, lambda out: documents(out, user, roster, records)
        )
        first_phase = s.measure(start)
        levels = peak()
        paper = compare(user)
        total = s.measure(start)
    files = {u.DECISIONS: data, u.RECORDS: c.rows(u.W / u.RECORDS, records)}
    u.publish(
        STAGE,
        t,
        b,
        check=pin,
        files=files,
        application=about,
        load_s=ready - first,
        resting_bytes=base,
        documents=len(records),
        peak=levels,
        document_phase=first_phase,
        paper=paper,
        whole_board=total,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
