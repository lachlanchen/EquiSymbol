"""Probe the dependence of a document quotation on one proposed spelling."""

import string
from dataclasses import dataclass

from equisymbol import scan_plane as plane
from radial.stream_folio import Folio, Glyph


def successor(char):
    for names in (string.digits, string.ascii_lowercase, string.ascii_uppercase):
        if char in names:
            return names[(names.index(char) + 1) % len(names)]
    return None


@dataclass(frozen=True)
class Change:
    site: int
    ink: Glyph


def arms(keys, physical, i, j):
    """Return changes at absolute positions, fixed before re-reading."""
    if not 0 <= i < j <= len(keys):
        raise ValueError("No answer interval")
    atlas = plane.atlas()
    palette = {plane.pixels(item) for item in atlas}

    def code(n):
        k = int(keys[n])
        if not 1 <= k <= len(atlas):
            return None
        return successor(plane.NAMES[k - 1])

    def known(n):
        return atlas[int(keys[n]) - 1]

    inner = next((n for n in range(i, j) if code(n)), None)
    if inner is None:
        return "no_alphanumeric", {}
    cut = physical(inner)
    if plane.pixels(cut) in palette:
        return "already_named", {}
    changes = dict(
        same=Change(inner, known(inner)),
        own=Change(inner, cut),
        next=Change(inner, atlas[plane.NAMES.index(code(inner))]),
    )
    others = sorted(
        (x for x in range(len(keys)) if not i <= x < j and code(x)),
        key=lambda x: (abs(inner - x), x),
    )
    for x in others:
        moved = physical(x)
        if plane.pixels(moved) in palette:
            continue
        changes.update(
            outside_same=Change(x, known(x)),
            outside_own=Change(x, moved),
            foreign=Change(inner, moved),
        )
        break
    return "eligible", changes


def choices(sheet, first):
    if first["camera"] != "scan":
        return "other_camera", {}
    if first["status"] != "ok":
        return "no_answer", {}

    def image(i):
        return plane.glyph(sheet.ink, sheet.page.locations[i])

    return arms(sheet.page.keys, image, first["start"], first["end"])


def as_if(sheet, change, reply):
    # Reconstruct locally. Never call the editor or the language model.
    if reply["status"] != "ok":
        assert reply["stop"] == "missing" and not reply["text"]
        return None
    i, j = reply["start"], reply["end"]
    a = sheet.slice(i, j)
    if change is None or not i <= change.site < j:
        return a
    k = change.site - i
    current = list(a["visual"].cells)
    current[k] = change.ink.anonymous()
    actual = Folio(tuple(current))
    force = [n for n in a["unknown"] if n != k]
    codes = plane.project(actual.cells, unknown=force)
    text = plane.terminal(codes)
    a.update(
        visual=actual,
        codes=codes,
        unknown=[n for n, c in enumerate(text) if c == plane.UNKNOWN],
        text=text,
        changed=[k],
    )
    return a


def serial(answer, store, witness):
    row = {k: v for k, v in answer.items() if k not in ("visual", "original", "codes")}
    if row.get("status", "ok") == "ok":
        row.update(
            original=store.glyphs(answer["original"]),
            visual=store.glyphs(answer["visual"]),
            codes=witness.codes(answer["codes"]),
        )
    return row


def sealed(reply, change, base, store, witness):
    expected = as_if(base, change, reply)
    if expected is None:
        return
    assert reply["stop"] == "interval" and reply["camera"] == "scan"
    for k, v in serial(expected, store, witness).items():
        assert reply[k] == v, k
    if change and reply["changed"]:
        at = change.site - reply["start"]
        assert at == reply["changed"][0]
        assert plane.pixels(expected["visual"].cells[at]) == plane.pixels(change.ink)
        known = any(plane.pixels(g) == plane.pixels(change.ink) for g in plane.atlas())
        assert (at in reply["unknown"]) is (not known)
        assert (reply["text"][at] == plane.UNKNOWN) is (not known)
