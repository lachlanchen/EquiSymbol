"""Check document pointers against every training label, with no held input and no model."""

from hashlib import sha256
from time import perf_counter
import sys
import numpy as np

from research.stream_open_sign_data import TARGET, OUT, LOCAL, verify, read, write, sha
from research.stream_shelf import reader, PUBLIC
from research.emit_stream_inline import cpu, receipt
from radial.stream_drawing_book import addresses, fetch
from radial.stream_shelf import Page
from radial.stream_edition import portfolio
from research.stream_dialogue_panel import views, edition


def verify_links(pin):
    t = perf_counter()
    cg = cpu()
    verify(pin)
    out = OUT / "lookup" / "directory.json"
    assert not out.exists()
    mapping = np.load(LOCAL / "bank.npz")["classes"]
    abc = read(TARGET / "alphabet.json")
    labels = [abc[i] for i in mapping]
    direct = 0
    pages = 0
    offered = 0
    passages = 0
    illustrated = 0
    pictures = 0
    digests = set()
    with reader() as s:
        start = perf_counter()
        ids = addresses(s, labels)
        sub = perf_counter()
        payload = fetch(s, ids)
        end = perf_counter()
        for label, data in zip(labels, payload, strict=True):
            expected = s.lookup(label)
            if not data:
                assert expected is None
                continue
            page = Page.from_bytes(data)
            assert page == expected
            items = portfolio(page)
            photos = views(s, items)
            assert len(photos) == len(items)
            tone, origin, _ = edition.references(page)
            pages += 1
            direct += int(page.head == label)
            offered += int(bool(items))
            illustrated += int(len(items) >= 2)
            passages += int(
                len(items) >= 2 and tone is not None and origin is not None and origin.field != "hint"
            )
            pictures += len(photos)
            digests.update(c.digest for c in photos)
        result = dict(
            input=pin,
            index=s.identity,
            library=sha(PUBLIC / "fit.json"),
            labels=len(labels),
            matched=pages,
            literal=direct,
            one_or_more=offered,
            two_or_more=illustrated,
            with_tone_and_origin=passages,
            pictures=pictures,
            distinct=len(digests),
            pointers_sha256=sha256(ids).hexdigest(),
            bytes=len(ids),
            compressed=sum(len(p) for p in payload if p),
            build_seconds=sub - start,
            mount_seconds=end - sub,
            sources={
                k: sha(k)
                for k in (
                    "research/verify_stream_drawing_directory.py",
                    "radial/stream_drawing_book.py",
                    "radial/stream_shelf.py",
                    "radial/stream_edition.py",
                )
            },
            cost=receipt(cg, t),
        )
        write(out, result)
        print(sha(out), pages, direct, illustrated, passages, pictures, len(digests), flush=True)


if __name__ == "__main__":
    verify_links(*sys.argv[1:])
