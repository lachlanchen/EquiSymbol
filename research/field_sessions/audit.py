"""Reopen a picture without supplied class labels and ask again using only marks."""

from __future__ import annotations

from hashlib import sha256
import json
from equisymbol import field
from equisymbol.scan_plane import picture_query
from radial.stream_folio import Folio
from research.document_reading import witness


KEYS = (
    "camera",
    "status",
    "stop",
    "start",
    "end",
    "locations",
    "text",
    "unknown",
    "original",
    "visual",
)


def signature(image):
    return sha256(witness.pack(image)).hexdigest()


def plain(x):
    # Coordinates and hole lists can be native tuples in memory.
    return json.loads(json.dumps(x, ensure_ascii=False, allow_nan=False))


def visible(x):
    return plain({k: x.get(k) for k in KEYS})


def digest(data):
    raw = json.dumps(
        data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return sha256(raw.encode()).hexdigest()


def unlabelled(model, page, q):
    if page.camera == "scan":
        raw = Folio(tuple(picture_query(q)))
    else:
        raw = model.language.prepare(q).working.visual
    bare = raw.strip_labels()
    transported = Folio.join(bare.pages(limit=256))
    if transported.cells != bare.cells:
        raise ValueError("Question no longer matches")
    return transported


def export(page, y, archive, name):
    """Produce the normal display files, then read them as an independent recipient."""
    picture = field.quote(y, archive, name, True, True)
    details = dict(camera=page.camera, **{k: y.get(k) for k in KEYS[1:-2]})
    matching = True
    readable = False
    if y["status"] == "ok":
        i, j = y["start"], y["end"]
        if not 0 <= i < j <= len(page):
            raise ValueError("Invalid selected address")
        for stream, saved in (("original", "source"), ("visual", "answer")):
            marks = Folio.join(archive.files[n] for n in picture[saved]["frames"])
            details[stream] = signature(marks)
            if signature(y[stream]) != details[stream] or len(marks) != j - i:
                raise ValueError("Replay from numbered pictures changed the output")
            matching &= (
                signature(page.slice(i, j, original=stream == "original"))
                == details[stream]
            )
        s = picture["spelling"]
        readable = s["text"] is not None and s["text"] != ""
        if readable:
            ids = field.codes.decode(archive.files[s["field"]]).ids
            if s["holes"] or tuple(s["tokens"]) != tuple(ids) or y["text"] != s["text"]:
                raise ValueError("Sign packet changed a complete spelling")
        elif "field" in s or s["tokens"] is not None:
            raise ValueError("Cannot project an unknown")
    return picture, visible(details), matching, readable


def compare(row, earlier, matching, readable, probability=None):
    fields = [k for k, v in row.items() if v != earlier.get(k)]
    before = earlier.get("probability")
    drift = (
        abs(before - probability)
        if before is not None and probability is not None
        else None
    )
    return dict(
        printed=row["status"] == "ok",
        readable=readable,
        different=fields,
        same=not fields,
        correct_interval=matching,
        probability_drift=drift,
        digest=digest(row),
        stop=row["stop"],
        status=row["status"],
    )


def tally(rows):
    totals = {}
    for attempt in ("initial", "anonymous", "repeat"):
        data = [r[attempt] for r in rows]
        drift = [
            x["probability_drift"]
            for x in data
            if x.get("probability_drift") is not None
        ]
        first = next(
            (
                r
                for r in rows
                if not (r[attempt]["same"] and r[attempt]["correct_interval"])
            ),
            None,
        )
        totals[attempt] = dict(
            requests=len(data),
            failed=sum("error" in x for x in data),
            missing=sum(x.get("stop") == "missing" for x in data),
            printed=sum(x["printed"] for x in data),
            readable=sum(x["readable"] for x in data),
            anonymous_answer=sum(x["printed"] and not x["readable"] for x in data),
            unchanged=sum(x["same"] for x in data),
            coverage_errors=sum(
                not x["correct_interval"] for x in data if x["printed"]
            ),
            certified=sum(x["same"] and x["correct_interval"] for x in data),
            probability_changes=sum(d > 0 for d in drift),
            max_change=max(drift) if drift else None,
            first_failure=first["address"] if first else None,
        )
    return totals
