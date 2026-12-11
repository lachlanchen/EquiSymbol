import io
import json

from PIL import Image
from research import vision_intake as intake


def test_group_connected_to_held_pixels_is_blocked_across_encodings(tmp_path,monkeypatch):
    work=tmp_path/"state"
    registry=work/"images"
    registry.mkdir(parents=True)
    monkeypatch.setattr(intake,"WORK",work)
    image=Image.new("RGB",(10,10),"green")
    def encoded(level):
        buf=io.BytesIO()
        image.save(buf,format="PNG",compress_level=level)
        return buf.getvalue()
    raw=encoded(0); sha=intake.digest(raw)
    (registry/sha).write_bytes(raw)
    (tmp_path/"other.png").write_bytes(encoded(9))
    (work/"train.jsonl").write_text("")
    (work/"validation.jsonl").write_text(json.dumps(dict(prompt="old",group="old",image=sha))+"\n")
    (work/"test.jsonl").write_text("")
    p=tmp_path/"donation.jsonl"
    new=[dict(prompt="related",answer="answer",image="other.png",group="entire-family"),
         dict(prompt="also related",answer="a",group="entire-family")]
    new.extend(dict(prompt=f"new {i}",answer=f"answer {i}",group=f"book{i}") for i in range(5))
    p.write_text("\n".join(map(json.dumps,new)))
    dest=intake.register([p])
    held=next((work/"intake").glob("*.held.jsonl"))
    rows=[json.loads(s) for f in (dest,held) for s in f.read_text().splitlines()]
    assert len(rows)==5
    protected_group=json.loads(held.read_text().splitlines()[0])["group"]
    old_family=next(r["group"] for r in new if intake.digest(("declared-family/"+r["group"]).encode())==protected_group)
    second=tmp_path/"different-export.jsonl"
    extra=[dict(prompt="distinct request from held family",answer="a",group=old_family)]
    extra.extend(dict(prompt=f"unique {i}",answer="ok",group=f"novel-{i}") for i in range(3))
    second.write_text("\n".join(map(json.dumps,extra)))
    more=intake.register([second])
    assert "distinct request" not in more.read_text()+(work/"intake"/(more.stem+".held.jsonl")).read_text()


def test_reserved_book_wording_excludes_the_entire_new_source_family(tmp_path, monkeypatch):
    work = tmp_path / "state"
    work.mkdir()
    monkeypatch.setattr(intake, "WORK", work)
    for name in ("train", "validation", "test"):
        (work / (name + ".jsonl")).write_text("")
    receipt = tmp_path / "exclusions.json"
    receipt.write_text(json.dumps(dict(answers=[intake.normalized_key("Reserved wording.")])))
    monkeypatch.setattr(intake, "BOOK_RESERVATION", receipt)
    rows = [dict(group="book family", prompt="different prompt", answer="RESERVED  wording."),
            dict(group="book family", prompt="sibling", answer="a")]
    rows.extend(dict(group=str(i), prompt=f"good {i}", answer="ordinary") for i in range(4))
    source = tmp_path / "input.jsonl"
    source.write_text("\n".join(map(json.dumps, rows)))
    manifest = intake.register([source])
    held = work / "intake" / (manifest.stem + ".held.jsonl")
    assert {json.loads(s)["prompt"] for s in (manifest.read_text() + held.read_text()).splitlines()} == {
        f"good {i}" for i in range(4)}
