"""Return the actual top optical reading, including a single blank cell."""

from hashlib import sha256
from . import earlier
from .earlier import render, runtime, TYPE


def mark(text):
    if not isinstance(text, str) or len(text) != 1:
        raise ValueError("An optical reading is a single mark")
    # A blank is an optical outcome even though it is not a valid question.
    if text == " ":
        return earlier.lexicon().alphabet.spelling.render(b" ").strip_labels()
    return earlier.reading.spelled(text)


class Reader(earlier.Reader):
    """Same optics, learned weights and ranking as the original early reader."""

    def read(self, data):
        strip, candidates = self.predict(data)
        src, tape, raw = render(strip)
        files = {"drawings.eqg": tape, "drawings.png": raw}
        status = "suggestion" if candidates else "abstain"
        answer = None
        if candidates and candidates[0]["text"] == " ":
            status = "blank"
        if candidates:
            answer, wire, img = render(mark(candidates[0]["text"]))
            files.update({"reading.eqg": wire, "reading.png": img})
        return runtime.Envelope(
            dict(
                format=TYPE,
                status=status,
                source=src,
                answer=answer,
                suggestions=candidates,
                sha256={k: sha256(v).hexdigest() for k, v in files.items()},
            ),
            files,
        )
