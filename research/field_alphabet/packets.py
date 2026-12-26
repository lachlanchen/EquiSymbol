"""Reconstruct every operation from its visible bytes and then check its score."""

from zipfile import ZIP_DEFLATED, ZipInfo
import math
import numpy as np
from radial.stream_folio import Folio
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import reading, field_alphabet as m
from research.visual_dialogue import common as c


def store(z, seen, raw):
    h = c.digest(raw)
    if h not in seen:
        meta = ZipInfo(h + ".eqg")
        meta.compress_type = ZIP_DEFLATED
        z.writestr(meta, raw)
        seen.add(h)
    return h


def archive(z, seen, bank, out):
    for step in out.records:
        _, _, data = bank.transfer(step["action"])
        assert store(z, seen, data) == step["packet"]
    return dict(
        flat=store(z, seen, out.packet.payload),
        trace=out.records,
        reason=out.status,
        fallback=out.fallback,
    )


def load(z, seen, h):
    raw = z.read(h + ".eqg")
    assert c.digest(raw) == h
    seen.add(h)
    return raw


def replay(z, seen, bank, record):
    sequence = record["trace"]
    assert 0 < len(sequence) <= m.CAP
    assert isinstance(record["fallback"], bool)
    parts, flat = [], []
    stop = False
    for step in sequence:
        assert not stop
        data = load(z, seen, step["packet"])
        cell, stream = bank.receive(data)
        assert len(stream) == step["count"]
        assert stream.fingerprint == step["surface"]
        assert cell == step["action"]
        assert bank.transfer(cell)[2] == data
        values = step["scores"]
        assert tuple(u is not None for u in values) == bank.available
        valid = np.array([u for u in values if u is not None], dtype=np.float64)
        assert np.isfinite(valid).all()
        best = valid.max()
        assert values.index(best) == cell
        logp = -math.log(sum(math.exp(k - best) for k in valid))
        assert abs(step["log_p"] - logp) < 2e-6
        flat.extend(stream.cells)
        stop = cell == m.END
        if stop:
            assert not len(stream)
        elif cell < m.N:
            assert len(stream) == 1
            parts.append(dict(mark=stream.cells[0].digest))
        else:
            text = reading.channel(stream).spelling()
            assert text
            if parts and "text" in parts[-1]:
                parts[-1]["text"] += text
            else:
                parts.append(dict(text=text))
    assert stop or len(sequence) == m.CAP
    assert record["reason"] == ("end" if stop else "cap")
    # Require exact flat bytes, including the empty terminal reply.
    raw = load(z, seen, record["flat"])
    wanted = Folio(tuple(flat))
    assert (
        reading.opaque(raw) == wanted and Carrier.make(lexicon(), wanted).payload == raw
    )
    return dict(record=dict(stop="close" if stop else "cap", valid=stop, parts=parts))
