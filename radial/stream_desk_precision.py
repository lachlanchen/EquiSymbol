"""Precision of the independent, post-choice check in the interactive writer.

A full binary32 sum over a sharply peaked word distribution can differ
from exp(log_softmax) by more than the writer's verification tolerance.
Recompute this denominator in binary64 only at the verification boundary.
The chooser, the glyph law, the recorded step and the return wire all keep
their original inputs.
"""

from types import SimpleNamespace

from .stream_codec import V


def precise(callback):
    if callback is None:
        return None

    def observe(t, keys, scores, picked, logp):
        if scores.field is not None and picked.numel() == 1 and int(picked.item()) < V:
            scores = SimpleNamespace(
                field=scores.field,
                gate=scores.gate,
                words=scores.words.double(),
                ids=scores.ids,
                slots=scores.slots,
            )
            logp = logp.double()
        return callback(t, keys, scores, picked, logp)

    return observe


class AuditDecoder:
    def __init__(self, decoder):
        self.decoder = decoder

    @property
    def adapter(self):
        return self.decoder.adapter

    @adapter.setter
    def adapter(self, value):
        self.decoder.adapter = value

    def generate(self, *args, observe=None, **kw):
        return self.decoder.generate(*args, observe=precise(observe), **kw)


class Checked:
    def __init__(self, module):
        self.module = module

    def __getattr__(self, name):
        return getattr(self.module, name)

    def decoder(self, *args, **kw):
        return AuditDecoder(self.module.decoder(*args, **kw))
