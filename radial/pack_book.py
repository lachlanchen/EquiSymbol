"""Make a network-free reader from the two static files, using Python alone."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PIN = "c165367c0dd8fff45b3203333a5797266474d9397489b0f093559db40eec5478"


def unique(document, first, last="</script>"):
    if document.count(first) != 1 or last not in document.partition(first)[2]:
        raise ValueError("No unique data block")
    return document.partition(first)[2].partition(last)[0]


def signed(data, digest):
    if sha256(data).hexdigest() != digest:
        raise ValueError("Source bytes changed")
    return data.decode()


def combine(book, reader, pin):
    template = signed(book, pin)
    assets = json.loads(unique(template, '<script type="application/json" id="parameters">'))
    bundle = signed(reader, assets["modelFile"])
    weights = unique(bundle, '<script type="application/json" id="pack">')
    signed(weights.encode(), assets["modelJson"])
    csp = "connect-src 'self'"
    blank = 'id="base">null</script>'
    if template.count(blank) != 1 or template.count(csp) < 1:
        raise ValueError("Expected the online reader")
    return (
        template.replace(csp, "connect-src 'none'", 1)
        .replace(blank, 'id="base">' + weights + "</script>", 1)
        .encode()
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    if args.destination.resolve().is_relative_to((ROOT / "docs").resolve()):
        p.error("Choose a destination outside the public site")
    raw = combine((ROOT / "docs/book.html").read_bytes(), (ROOT / "docs/reader.html").read_bytes(), PIN)
    with args.destination.open("xb") as target:
        target.write(raw)
    print(sha256(raw).hexdigest(), len(raw))


if __name__ == "__main__":
    main()
