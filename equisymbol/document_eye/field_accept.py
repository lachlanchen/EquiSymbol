"""Require one exact visual spelling in a local directory before returning ink."""

from time import monotonic

from . import field_directory as d, field_station as station


def locate(index, path, task):
    """Compare decisions in the model's alphabet, with no typed shortcut."""
    if task not in ("entry", "date"):
        raise ValueError("Choose a heading or date")
    if not 5 <= len(path) <= 16:
        return None, "length"
    if not all(1 <= x <= 26 for x in path):
        raise ValueError("Invalid visual alphabet")
    chosen = None
    for i, spelling in enumerate(index.readings):
        if spelling == path:
            if chosen is not None:
                return None, "ambiguous"
            chosen = i
    if chosen is None:
        return None, "absent"
    if task == "date" and index.fields[chosen].tag is None:
        return None, "no_label"
    return chosen, "unique"


def unique(index, request, task):
    address, reason = locate(index, request.path, task)
    return d.Match(
        address, float(address is not None), "unique", len(index.readings)
    ), reason


def respond(net, volume, request, hit, task, edition, pin, *, reason=None):
    """Only the live selected raster is allowed to supply the answer."""
    index = volume.index
    envelope = d.deliver(index, net, request, hit, task, volume.render)
    address = None
    if hit.index is not None:
        spot = index.fields[hit.index]
        address = dict(
            book=volume.title,
            number=spot.sheet,
            count=len(index.details),
            pdf=index.pdf,
            rgb=index.details[spot.sheet - 1]["rgb"],
            rank=None,
        )
    envelope.record.update(
        mode=task,
        citation=address,
        edition=edition,
        release=pin,
        condition=reason,
        search=hit.method,
    )
    return envelope


def answer(desk, question, edition, task, *, method="unique"):
    if not isinstance(edition, str) or not station.qualified(
        desk.choice, task, edition
    ):
        raise ValueError("Choose a verified dictionary and reading")
    if method not in ("unique", "edit", "agreement"):
        raise ValueError("Unknown print match")
    start = monotonic()
    volume = desk.editions[edition]
    request = d.Request.take(desk.net, question)
    loaded = monotonic()
    if method == "unique":
        hit, reason = unique(volume.index, request, task)
    else:
        hit = volume.index.ask(request, methods=(method,))[method]
        reason = None
    chosen = monotonic()
    response = respond(
        desk.net, volume, request, hit, task, edition, desk.release, reason=reason
    )
    response.record.update(
        seconds=dict(
            encode=loaded - start, search=chosen - loaded, copy=monotonic() - chosen
        )
    )
    return response
