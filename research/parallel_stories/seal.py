"""Check every emitted mark and application record before the first reference join."""

from io import BytesIO
import sys
from zipfile import ZipFile
from PIL import Image
from radial.ilm.tokens import lexicon, partner_bytes
from equisymbol import story_app as app, story_card, first_mark
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue.print_run import recover
from equisymbol.document_eye.pages import photo
from . import study as s, emit as e
from .study import c


def verify(art, archive, book, checked, mode):
    files = {k: archive.read(v) for k, v in art["files"].items()}
    r = art["record"]
    assert all(c.digest(value) == art["files"][name] for name, value in files.items())
    # The producer inserts Root before Continue. The archive canonicalizes
    # JSON keys alphabetically. Restore precisely the producer's layout
    # before checking against its original, pre-serialization HTML digest.
    assert set(r["controls"]) == {"root", "continue"}
    screen = r | {
        "controls": {name: r["controls"][name] for name in ("root", "continue")}
    }
    response = app.Response(screen, files)
    assert response.summary() == art["summary"] and r["mode"] == mode
    assert (
        r["assets"]["check"] == app.QUALIFICATION
        and r["assets"]["actions"] == book.digest
    )
    assert c.digest(story_card.render(response)) == art["display"]
    visited = set()

    def decode(name, packet):
        if not packet:
            assert name + ".png" not in files and name + ".eqg" not in files
            return
        raw = files[name + ".eqg"]
        pixels = files[name + ".png"]
        visited.update((name + ".png", name + ".eqg"))
        assert c.digest(raw) == packet["packet"] and c.digest(pixels) == packet["png"]
        wire = Carrier.receive(lexicon(), raw)
        assert wire.corrections == 0 and len(wire.ink) == packet["marks"] == len(
            packet["boxes"]
        )
        assert len(wire.unidentified) == packet["unidentified"]
        assert packet["text"] == (
            None if wire.unidentified else "".join(wire.characters)
        )
        assert packet["addresses"] == (
            None if wire.unidentified else list(wire.addresses)
        )
        key = (packet["packet"], packet["png"])
        if key not in checked:
            with Image.open(BytesIO(pixels)) as im:
                assert im.format == "PNG" and recover(im, packet["boxes"]) == wire.ink
            checked[key] = packet["boxes"]
        else:
            assert checked[key] == packet["boxes"]
        return wire.ink

    for key in ("page", "question"):
        fields = r["documents"][key]
        original = decode(key, fields["input"])
        proposed = decode(key + "-proposed", fields["proposed"])
        assert 0 < len(original) == len(proposed)
    for key in ("root", "continue"):
        arg = r["controls"][key]
        out = decode(key, arg["proposed"])
        saved = decode(key + "-evidence", arg["evidence"])
        if out is None:
            assert saved is None and not arg["trace"]
        else:
            assert len(out) == len(saved) == len(arg["trace"])
    candidate = r["answer"]
    out = decode("answer", candidate["proposed"])
    actions = candidate["strips"]
    assert actions[-1]["terminal"] and not any(t["terminal"] for t in actions[:-1])
    n = 0
    words = []
    for t in actions:
        word = t["action"]
        assert t["start"] == n
        cells = book.actions[word]
        if t["terminal"]:
            if candidate["stop"] == "eos":
                assert not cells and word == first_mark.END
            else:
                assert candidate["stop"] == "cap" and n + len(cells) > first_mark.LIMIT
        else:
            n += len(cells)
            assert cells
            words.append(word)
        assert t["end"] == n
    assert book.cells_for(words) == out
    assert set(files) == visited
    return files


def same_source(raw, out):
    with Image.open(BytesIO(out)) as image:
        a = image.convert("RGBA")
        b = photo(raw).convert("RGBA")
        assert (a.size, a.tobytes()) == (b.size, b.tobytes())


def main(pin):
    start = s.start("seal", s.R / "seal.py", s.path("read"), *e.dependencies())
    returned = s.read("read", pin)
    e.authenticate(returned["verified_choice"])
    data = s.read("reserve", returned["reserve"])
    book = first_mark.Strips(
        Carrier.receive(lexicon(), app.traces.checked("study/alphabet.eqg")),
        partner_bytes(),
    )
    checked = {}

    def load(name):
        return c.consume(s.W / name, returned["files"][name])

    failed = completed = 0
    with ZipFile(s.W / e.GALLERY) as archive:
        for (key, page, question), row in zip(
            e.originals(data), load(e.ROWS), strict=True
        ):
            assert {k: row[k] for k in key} == key
            if "problem" in row:
                assert "artifacts" not in row
                failed += 1
                continue
            art = row["artifacts"]
            assert art["record"]["inputs"] == dict(page="image", question="image")
            blobs = verify(art, archive, book, checked, returned["mode"])
            same_source(page, blobs["page.png"])
            same_source(question, blobs["question.png"])
            completed += 1
            if completed % 48 == 0:
                print(completed, flush=True)
        extra = {}
        for r in load(e.SAMPLE):
            item = r["artifacts"]
            assert set(item["record"]["inputs"].values()) == {r["kind"]}
            verify(item, archive, book, checked, returned["mode"])
            group = extra.setdefault(r["i"], {})
            assert r["kind"] not in group
            group[r["kind"]] = (item["summary"], item["files"].get("answer.eqg"))
    assert len(extra) == 2 and all(
        set(g) == {"text", "glyphs", "tokens"}
        and all(pair == g["text"] for pair in g.values())
        for g in extra.values()
    )
    assert completed + failed == 3 * data["questions"] and failed == returned["failed"]
    s.finish(
        "seal",
        start,
        read=pin,
        reserve=returned["reserve"],
        verified=True,
        complete_files=completed,
        failed=failed,
        requests=completed + failed,
        unique_packets=len(checked),
        frontends=6,
        mode=returned["mode"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
