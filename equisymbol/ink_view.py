"""An offline inspector for the actual emitted image cells of one invocation."""

from __future__ import annotations

from base64 import b64encode
from pathlib import Path
import json
from PIL import Image

from radial.stream_folio import png
from .continuation import History


def decision_indices(history):
    """Map cells to decisions, skipping controls but retaining their offsets."""
    result = []
    for i, e in enumerate(history.events):
        if e == "stamp":
            result.append(i)
        elif isinstance(e, int):
            result.extend([i] * e)
    if len(result) != len(history.visual):
        raise ValueError("Unexpected width in visual reply")
    return result


def inspect_ink(result, prior, summary):
    pool = {}

    def picture(g):
        key = g.digest
        if key not in pool:
            raw = Image.frombytes("RGBA", (g.width, g.height), g.rgba)
            pool[key] = {"w": g.width, "h": g.height, "src": b64encode(png(raw)).decode("ascii")}
        return key

    def row(folio):
        return [picture(g) for g in folio.cells]

    suffix = History.from_reply(result.reply)
    readings = summary["suffix"].get("readings")
    data = dict(
        page=row(result.question.working.visual),
        source=row(result.source.working.visual) if result.source is not None else [],
        prefix=row(prior.visual),
        new=row(suffix.visual),
        bank=pool,
        cells=readings["cells"] if readings else None,
        origins=[
            dict(action=c.action, field=c.field, position=c.position, observed=picture(c.observed))
            for c in result.citations
        ],
        events=list(suffix.events),
        where=decision_indices(suffix),
        kept=len(prior.events),
        stop=summary["stop"],
        head=summary["writer"],
        sha=summary["weights"],
        n=summary["parameters"],
    )
    # The manifest is inert JSON inside a raw script element. Preserve arbitrary
    # labels while excluding any literal tag including the closing delimiter.
    encoded = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    template = Path(__file__).with_name("ink_view.html").read_text("utf8")
    if template.count("%%REPORT%%") != 1:
        raise ValueError("Malformed visual inspector")
    return template.replace("%%REPORT%%", encoded).encode("utf8")
