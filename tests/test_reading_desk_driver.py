"""Synthetic transport and layout checks. No trained answers or benchmark pages."""

import json
from types import SimpleNamespace
from PIL import Image, ImageDraw
from test_reading_desk_tools import engine as engine
from research.reading_desk import operate as pilot
from research.reading_desk.pages import ASK
from equisymbol.visual_dialogue import ink_slots as slots, ink, prompt
from radial.stream_folio import png
from equisymbol import reading_desk as desk

pytest_plugins = ["test_answer_region_inspect"]


def test_driver(engine, monkeypatch, tmp_path):  # noqa: F811
    e, _, _ = engine
    original = pilot.Base.start

    def fast(self):
        original(self)
        self.p.set_default_timeout(6600)

    monkeypatch.setattr(pilot.Base, "start", fast)
    m = e.reader
    base = m.inspect

    def see(obj):
        if isinstance(obj, bytes):
            return desk.reading.take(desk.layout.Page.take(ink.photo(obj), ()))
        return base(obj)

    monkeypatch.setattr(m, "inspect", see)
    # Two unrestricted optical decisions before a fixture stop.
    pos = [0]

    def stop(module, args, out):
        pos[0] += 1
        if pos[0] % 3 == 0:
            out[..., prompt.END] = 400
        return out

    hook = m.net.lm_head.register_forward_hook(stop)
    synthetic = tmp_path / "fixture"
    synthetic.mkdir()
    out = tmp_path / "run"
    out.mkdir()
    img = Image.new("RGB", (120, 62), "white")
    rect = (11, 21, 33, 39)
    ImageDraw.Draw(img).rectangle((11, 21, 32, 38), fill="black")
    for f in ("folio", "sun"):
        img.save(synthetic / (f + ".png"))
    for k in ("/tables.png", "/cup.png"):
        monkeypatch.setitem(desk.ASSETS, k, (synthetic / "folio.png", "image/png"))
    monkeypatch.setattr(pilot, "A", synthetic)
    monkeypatch.setattr(
        slots, "locate", lambda net, p: [slots.Slot(rect, (20, 40), 0.98)]
    )

    def query(q):
        glyph = desk.reading.Glyph.from_image(img)
        strip = desk.reading.Folio((glyph,))
        packet = desk.reading.Carrier.make(desk.reading.lexicon(), strip)
        pictures = {
            "answer.eqg": packet.payload,
            "originals/0.png": png(glyph.original()),
        }
        rec = dict(
            status="opened",
            title=dict(name="example"),
            model=dict(called_general=False),
            direction=dict(reverse=False),
            rows=[dict(original="originals/0.png", label="Test only", credits=[])],
            files={k: pilot.digest(v) for k, v in pictures.items()},
        )
        return SimpleNamespace(export=lambda: (rec, pictures))

    monkeypatch.setattr(e.book, "ask", query, raising=False)
    # Use a one-byte alphabet for packet conversion in this small random model.
    monkeypatch.setattr(
        desk.workspace.exchange, "pieces", lambda o: m.proc.tokenizer.decode(o["ids"])
    )
    args = dict(
        ask=dict(ASK, coffee=[ASK["coffee"][0], "Which?"], observe="What?"),
        ledgers=[dict(name="folio", queries=["First?", "Last?"])],
    )
    try:
        result = pilot.serve(e, out, args)
        assert result["port_closed"] and len(result["parcel"]["folio"]) == 4
        assert (
            result["extra"]["glyphs"]["question_png"]
            == result["extra"]["tokens"]["question_png"]
        )
        from research.reading_desk import browser as inspect
        from copy import deepcopy

        replay = json.loads(json.dumps(result, allow_nan=False))
        assert set(inspect.verify_table(replay)) == {"tokens", "glyphs"}
        monkeypatch.setattr(inspect.s, "A", synthetic)
        rows = []
        first = replay["parcel"].pop("folio")
        for lang in ("en", "zh"):
            for layout in (0, 1):
                k = f"parcel-{lang}-{layout}"
                img.save(synthetic / (k + ".png"))
                replay["parcel"][k] = deepcopy(first)
                rows.append(
                    dict(
                        name=k,
                        boxes=[list(rect), [0, 0, 4, 7]],
                        queries=["First?", "Last?"],
                        expected=[0, 1],
                        crop_rgb=[ink.visual_hash(img.crop(rect)), None],
                    )
                )
        verdict = inspect.check_crops(rows, replay, out)["summary"]
        assert len(verdict) == 4 and all(
            r["complete"] == 4
            and r["exact"] == r["detected"] == 2
            and r["correct_both_layouts"] == 1
            for r in verdict.values()
        )
    finally:
        hook.remove()
