"""Verify every written problem before asking the writer for a single answer."""

from collections import Counter
from zipfile import ZipFile
import sys
import cv2
import torch
from radial.ilm.tokens import vocabulary
from equisymbol.glyph_studio import profile, session
from research.written_numbers import panel, study as arithmetic
from . import study as s
from .study import c

RULE = "8a7dbe46eee43df2013438015ff52c2593e7edfdc924010652f8c6368671b1ba"


def main(check):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    profile.enable()
    from equisymbol.glyph_studio.numerals import opening

    t, b = s.start(
        "keyboard",
        s.S / "keyboard.py",
        s.APP / "numerals.py",
        s.APP / "profile.py",
        s.APP / "__init__.py",
        c.check(s.P / "input-rule.md", RULE),
        c.check(arithmetic.path("check"), check),
        "equisymbol/letter_parts/marks.py",
        "equisymbol/letter_parts/alphabet.py",
    )
    v = arithmetic.read("check", check)
    report = arithmetic.read("result", v["result"])
    replay = arithmetic.read("reopen", report["reopen"])
    sources = arithmetic.read("panel", replay["panel"])
    contacts = Counter()
    assert not torch.cuda.is_available()
    old = Counter()
    with session(False) as app, ZipFile(arithmetic.file(sources, panel.PIXELS)) as z:
        for n, row in enumerate(arithmetic.rows(sources, panel.QUESTIONS), 1):
            text = row["text"]
            assert c.digest(text) == row["source"]
            target = panel.contents(z, row["typed"], "eqr")
            assert c.digest(target) == row["typed"]
            packet, words = opening(text)
            ids, from_ids = opening(list(vocabulary().encode(text)))
            assert text == words == from_ids and packet == target == ids
            assert app.app.observe(packet, "rows").doc.eqr == packet and opening(
                packet
            ) == (packet, None)
            k = row["corpus"]
            if contacts[k] < 2:
                before = app.app.observe(text, "rows").doc.eqr
                old[k] += int(before == target)
            contacts[k] += 1
            if n % 100 == 0:
                print(n, "all exact", flush=True)
    assert sum(contacts.values()) == 900 and len(contacts) == 3
    assert not torch.cuda.is_initialized()
    s.close(
        "keyboard",
        t,
        b,
        None,
        {},
        total=n,
        typed=n,
        token_lists=n,
        saved=n,
        by_collection=contacts,
        previous_first_two=old,
        source=replay["panel"],
        check=check,
        prior_log="03192544c5cc077c4ecf34d4368fcae93add02c638c6a723a034cb71cd7de6d3",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
