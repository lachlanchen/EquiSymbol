"""Program history uses only what the reader actually gave the user."""

import torch
from PIL import Image
from equisymbol import amount_eye as eye, rolling_report as app
from research.rolling_report.check import arithmetic, numeric


def test_displayed_operands(monkeypatch):
    sw = app.sw
    net = eye.Reader().eval()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.head[-1].bias[eye.amt.ACTIONS.index((-2, -1, "add"))] = 50.0
    program = eye.Eye(net, "context", 0.8)
    img = Image.new("RGB", (160, 180), "gray")
    out = iter([("eos", "3"), ("eos", "4"), ("limit", "8"), ("eos", "10")])

    def fallback(writer, photo, previous, question):
        status, text = next(out)
        return sw.Reply("general", status, sw.printed(text))

    monkeypatch.setattr(app, "call", fallback)
    client = app.Session(None, img, program)
    assert client.ask("First").reply.text == "3"
    assert client.ask("Second").reply.text == "4"
    z = client.ask(sw.printed("Total?").payload)
    assert z.reply.text == "7" and z.plan["program"]["turns"] == [1, 2]
    assert sw.observe(z.reply.answer.payload).marks.payload == z.reply.answer.payload
    assert client.ask("Again").reply.text == "11"
    fresh = app.Session(None, img, program)
    assert fresh.ask("First").reply.stop == "limit"
    assert fresh.ask("Second").reply.text == "10"
    # The printed 8 was cut off. Even though it looks numeric it is not an operand.
    monkeypatch.setattr(
        app, "call", lambda *_: sw.Reply("general", "eos", sw.printed("1"))
    )
    assert fresh.ask("Total?").plan["decision"] == "unavailable"


def test_decimal_verifier():
    assert numeric("1,2") is None
    for u in ("0", "25", "3.125", "10%", "-4,000.9", "1.61000", "1.000005"):
        for v in ("0", "7", "3.625", "7.2%", "-1,300.6"):
            for k in ("add", "subtract", "divide", "change", "multiply"):
                assert eye.amt.fixed(
                    eye.amt.evaluate(k, eye.amt.number(u), eye.amt.number(v))
                ) == arithmetic(k, u, v)
