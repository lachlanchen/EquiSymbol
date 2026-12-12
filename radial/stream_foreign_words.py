"""Project native mixed documents through the partner's visible alphabet.

Text is byte-exact. A glyph is a single local action, even when no spelling
exists in *either* vocabulary. Fixed control words are never interpreted in
a content span. No image in this file can create a new chat turn.
"""

from __future__ import annotations
from .stream_codec import V, USER, PICTURE, ASSISTANT, END, START, LIMIT
from .stream_folio import Folio
from .stream_local_words import Message, Line, Bound, Realization, PICTURES
from .stream_partner import CONTENT, OPEN, CLOSE, STOPS
from .stream_weave import Bank, weave

FIRST = 163840
CONTEXT = 2048


def native_message(native, request):
    """Unpack source-only or supervised *serialized* messages for transduction."""
    prompt, answer, names = request.prompt, request.target, request.objects
    if (
        prompt[:1] != (START,)
        or prompt[-2:] != (END, ASSISTANT)
        or not names
        or len(set(names)) != len(names)
    ):
        raise ValueError("bad native request")
    lines = {}

    def read(ids):
        seq = []
        buf = bytearray()

        def flush():
            if buf:
                seq.append(buf.decode("utf-8"))
                buf.clear()

        for k in ids:
            if 0 <= k < LIMIT:
                buf.extend(native.alphabet.words[k])
            elif V <= k < V + len(names):
                flush()
                seq.append(names[k - V])
            else:
                raise ValueError("control in native message")
        flush()
        return Line(tuple(seq))

    cursor = 1
    expected = (PICTURE, USER) if prompt[1] == PICTURE else (USER,)
    for tag in expected:
        if prompt[cursor] != tag:
            raise ValueError("wrong order")
        end = prompt.index(END, cursor + 1)
        lines[tag] = read(prompt[cursor + 1 : end])
        cursor = end + 1
    if cursor != len(prompt) - 1:
        raise ValueError("extra native role")
    if answer and answer[-1] != END:
        raise ValueError("missing supervision stop")
    obj = Message(lines[USER], lines.get(PICTURE), read(answer[:-1]) if answer else None)
    if obj.bind(native.alphabet.encode) != request:
        raise ValueError("noncanonical native record")
    return obj


def bind(lexical, message: Message, *, handles=False, history=()):
    """Fixed role skeleton, with one uncoded input per picture in *both* arms."""
    if len(history) > 16:
        raise ValueError("shorten the dialogue")
    buf = []
    names = {}

    def tokens(text):
        v = lexical(text)
        if not all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < CONTENT for i in v):
            raise ValueError("outside ordinary text")
        return v

    def begin(role):
        buf.extend((OPEN, *tokens(role + "\n")))

    def end():
        buf.extend((CLOSE, *tokens("\n")))

    for u, a in history:
        for role, s in (("user", u), ("assistant", a)):
            begin(role)
            buf.extend(tokens(s))
            end()

    def pieces(row, reply=False):
        result = []
        stream = []

        def flush():
            if stream:
                result.extend(tokens("".join(stream)))
                stream.clear()

        for k in row.pieces:
            if isinstance(k, str):
                stream.append(k)
            else:
                if reply and k not in names:
                    raise ValueError("foreign output picture")
                slot = names.setdefault(k, len(names))
                if not handles or not reply:
                    flush()
                    result.append(FIRST + slot)
                if handles:
                    stream.append(f"[G{slot+1}]")
        flush()
        return result

    begin("user")
    if message.page is not None:
        buf.extend(pieces(message.page))
        buf.extend(tokens("\n\n"))
    buf.extend(pieces(message.user))
    end()
    begin("assistant")
    if not 1 <= sum(i >= FIRST for i in buf) <= PICTURES:
        raise ValueError("need one to 128 local pictures")
    target = (*pieces(message.answer, True), CLOSE) if message.answer is not None else ()
    if len(buf) + max(0, len(target) - 1) > CONTEXT:
        raise ValueError("local word context exceeded")
    return Bound(tuple(buf), target, tuple(names))


def output(partner, native, bank: Folio, actions, *, handles=False):
    """Materialize every action as ink before deciding on a text projection."""
    seq = tuple(actions)
    if partner.static != CONTENT or partner.start != FIRST or not bank or len(bank) > PICTURES:
        raise ValueError("expected the assisted alphabet and local bank")
    if any(
        not isinstance(i, int)
        or isinstance(i, bool)
        or not (0 <= i < CONTENT or i in STOPS or (not handles and FIRST <= i < FIRST + len(bank)))
        for i in seq
    ) or any(i in STOPS for i in seq[:-1]):
        raise ValueError("illegal generated local word")
    code = partner.code.pack(seq)
    check = partner.code.recover(code)
    if check.ids != seq or any(any(v) for v in check.errors):
        raise RuntimeError("balanced word transport changed")
    visible = []
    projected = []
    copies = []
    valid = True
    buf = bytearray()
    alphabet = partner.alphabet
    spelling = alphabet.spelling

    def flush():
        nonlocal valid
        if not buf:
            return
        line = spelling.render(bytes(buf))
        data = spelling.bytes(line)
        if data != buf:
            raise RuntimeError("noninvertible byte painting")
        try:
            projected.append(data.decode())
        except UnicodeDecodeError:
            valid = False
        visible.extend(line.cells)
        buf.clear()

    for k in check.ids:
        if k in STOPS:
            break
        if k < CONTENT:
            action = alphabet.action(k)
            if alphabet.address(action) != k:
                raise ValueError("nonphysical lexical output")
            buf.extend(spelling.bytes(action))
        else:
            flush()
            copies.append(k - FIRST)
            projected.append("\ufffc")
            visible.append(bank.cells[k - FIRST].anonymous())
    flush()
    raw = "".join(projected) if valid else None
    if handles and valid:
        resolved = weave(raw, spelling, Bank.empty().include(bank))
        visible = resolved.surface.cells
        copies = [i.address for i in resolved.inserted]
    if valid:
        readback, partner_receipt = partner.transfer(Folio(tuple(visible)))
        done, final = native.transfer(readback.cells)
        final = dict(final, partner=partner_receipt)
    else:
        # Surface includes unmatched bytes. They travel as images, without
        # interpreting invalid UTF-8 as text or silently replacing the bytes.
        done, final = native.transfer(Folio(tuple(visible)))
    return Realization(
        done.cells, seq, tuple(copies), valid, "eos" if seq and seq[-1] in STOPS else "cap", raw, final
    )
