"""A stateless bookmark for the native question and learned focus.

It carries an anonymous combined query and a row of ink, never the answer.
Keep it private. Checksums detect mistakes, not deliberate substitution.
"""

from __future__ import annotations

from base64 import b64decode, b64encode
from dataclasses import dataclass
from hashlib import sha256
import json

from radial.stream_folio import Folio

FORMAT = "EquiSymbol/Focus/1"
MAXIMUM = 2 << 20
UNKNOWN = 2
DECLINE = "09d73f85b70e02f23ad22545d688e3bf52f2ef08dbac20739f45051f1015bccb"


def encode(x):
    return b64encode(x).decode("ascii")


def bytes_of(data):
    return json.dumps(
        data, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    ).encode("ascii")


def digest(raw):
    return sha256(raw).hexdigest()


def source(page):
    # For an exported token array, whitespace between numbers has no significance.
    k = page["kind"]
    data = page["data"]
    if k == "ids":
        data = bytes_of(json.loads(data))
    else:
        data = data.encode("utf8")
    h = sha256(k.encode() + b"\0")
    h.update(data)
    return h.hexdigest()


def unique(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("Repeated bookmark property")
        out[k] = v
    return out


def load_bytes(raw):
    if not isinstance(raw, bytes) or not 1 <= len(raw) <= MAXIMUM:
        raise ValueError("Use a saved visual bookmark")
    data = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError("Unknown bookmark")
    return data


def capture(step, page, release):
    from . import focus_strip as dots, turn_reader as t

    if step.probability is None or not 1 <= step.question <= step.combined <= 256:
        raise ValueError("The reader has no positional focus")
    query = step.observation.question.strip_labels()
    packet = t.Carrier.make(t.lexicon(), query)
    if packet.corrections or packet.ink != query or len(query) != step.combined:
        raise ArithmeticError("Question could not be transferred losslessly")
    image = dots.ribbon(step.probability)
    item = dict(
        format=FORMAT,
        page=page,
        reader=release,
        n=len(step.probability),
        last=step.question,
        query=encode(packet.payload),
        focus=encode(image),
        raster=digest(image),
        distribution=digest(step.probability.astype("<f8").tobytes()),
    )
    return dict(**item, check=digest(bytes_of(item)))


@dataclass(frozen=True)
class State:
    context: Folio
    question: Folio
    prior: object
    signature: str


def restore(data, page, release):
    from . import focus_strip as dots, turn_reader as t

    if not isinstance(data, dict) or set(data) != {
        "format",
        "page",
        "reader",
        "n",
        "last",
        "query",
        "focus",
        "raster",
        "distribution",
        "check",
    }:
        raise ValueError("Incomplete bookmark")
    item = {**data}
    key = item.pop("check")
    if (
        data["reader"] != release
        or data["page"] != page
        or data["format"] != FORMAT
        or not isinstance(data["last"], int)
        or isinstance(data["last"], bool)
        or not all(
            isinstance(data[k], str)
            for k in ("query", "focus", "raster", "distribution")
        )
        or len(data["query"]) + len(data["focus"]) > MAXIMUM
        or digest(bytes_of(item)) != key
    ):
        raise ValueError("Use the same reader and the same page")
    image = b64decode(data["focus"], validate=True)
    if digest(image) != data["raster"]:
        raise ValueError("Altered attention image")
    posterior = dots.resolve(image, data["n"])
    carrier = t.Carrier.receive(t.lexicon(), b64decode(data["query"], validate=True))
    if carrier.corrections or not 1 <= data["last"] <= len(carrier.ink) <= 256:
        raise ValueError("Missing glyphs in the previous query")
    strip = carrier.ink.strip_labels()
    return State(
        strip, Folio(strip.cells[-data["last"] :]), posterior, data["distribution"]
    )


def recover(session, state):
    import numpy as np
    from . import turn_reader as t

    # The instantaneous focus depends on this combined visual query alone.
    before = session.page.observe(state.context)
    rows = tuple(
        session.engine.system.attention.read(p, *x) for p, x in before.fields()
    )
    column = np.concatenate([z[1] for z in rows], axis=0).astype(np.float64)[:, 0]
    posterior = t.softmax(column)
    if digest(posterior.astype("<f8").tobytes()) != state.signature:
        raise ValueError("The attention state was computed on a different installation")
    return posterior


def _test(step, prior):
    from . import focus_strip as dots

    i = step.output.left if step.output.word is None else len(prior) + step.output.word
    return dots.test_action(step.views, prior, i)


def follow(session, question, state, *, compact):
    """Resume before each follow-up. No gradients or changes to the original reader."""
    if session.engine.mode != "motion" or session.count != 0:
        raise ValueError("Use a fresh Motion session")

    def ask(prior):
        session.reset()
        session.last = state.question
        session.prior = prior
        session.count = 1
        return session.ask(question)

    certificate = None
    if isinstance(state, State):
        if session.page.n != len(state.prior):
            raise ValueError("Incompatible page geometry")
        if compact:
            step = ask(state.prior)
            certificate = _test(step, state.prior)
        if not certificate or not certificate.clear:
            step = ask(recover(session, state))
            mode = "recovered"
        else:
            mode = "certified"
    else:
        mode = "first"
        if state is not None:
            session.ask(state)
            mode = "replayed"
        step = session.ask(question)
    return step, describe(step, mode, certificate)


def describe(step, mode, certificate=None):
    from . import turn_reader as t

    baseline = t.decision(step.observation.windows, step.views)
    a = step.output
    moved = (a.left, a.right, a.word) != (baseline.left, baseline.right, baseline.word)
    return dict(
        route=mode,
        margin=None if certificate is None else certificate.margin,
        clearance=None if certificate is None else certificate.gap,
        slot=a.word,
        changed_choice=moved,
        used_focus=mode != "first",
    )
