"""Use a larger print field or copy explicitly named forms on the shared reader."""

from contextlib import contextmanager
from pathlib import Path
from time import monotonic

from . import serve, reading_desk
from .visual_dialogue import workspace

ASSETS = Path(__file__).with_name("ilm_ui")


def controls(js, *, named=True):
    code = js.decode()
    extension = (ASSETS / "reading_tools.js").read_text()
    init = f"const enableNames = {str(bool(named)).lower()};\n" + extension
    missing = 'lang("No matching entry for this reading.", "图册中未匹配到该条目。") + " " + data.status'
    for before, after in [
        ("whole ? asPassage(body) : body", "toolRequest(whole, body)"),
        ("  spanControls();", "  spanControls();\n  readingControls();"),
        (missing, "matchProblem(data)"),
        (
            "  out.replaceChildren(top);",
            '  out.replaceChildren(top);\n  if (data.mode === "named" && data.stream) showOrigin(out, data);',
        ),
        (
            'ui.zh = navigator.language.toLowerCase().startsWith("zh");',
            init + '\nui.zh = navigator.language.toLowerCase().startsWith("zh");',
        ),
    ]:
        if code.count(before) != 1:
            raise RuntimeError("Incompatible reader interface")
        code = code.replace(before, after)
    return code.encode()


def request(tab, msg):
    named = msg.get("op") == "named"
    if (
        msg.get("tab") != tab.token
        or not workspace.integer(msg.get("version"))
        or msg["version"] != tab.epoch
    ):
        raise ValueError("This reading changed. Please reopen the page.")
    if (
        msg.get("op") not in ("detail", "named")
        or set(msg) - {"op", "version", "tab", "input", "caption", "limit"}
        or (
            "input" in msg
            and (
                "caption" in msg
                or not isinstance(msg["input"], dict)
                or msg["input"].get("kind") != "text"
            )
        )
    ):
        raise ValueError("Use the current attachment or type a question.")
    if named and (tab.slot["page"] is not None or "limit" in msg):
        raise ValueError("Remove the open page to quote from the atlas.")
    if not named and (
        tab.slot["page"] is None
        or not workspace.integer(msg.get("limit"))
        or not 1 <= msg["limit"] <= 512
    ):
        raise ValueError("Attach a page and choose a limit from 1 to 512.")
    return reading_desk.question(tab, msg)


def report(reply, named, tick):
    info = reply.report
    output = dict(
        size=len(reply.glyphs) if reply.eqg else 0,
        first=None,
        seconds=monotonic() - tick,
        complete=info["complete"],
        stop=reply.stop,
        status=info.get("status"),
        trace=info,
        mode="named" if named else "ask",
        arm="atlas" if named else "ink",
        route="caption" if named else "2,560",
        text=None if named else reply.text,
    )
    if reply.eqg is not None:
        output.update(
            stream=workspace.encoded(reply.eqg),
            png=workspace.encoded(reply.png),
            hash=reply.glyphs.fingerprint,
        )
        if named:
            output.update(
                sheet=workspace.encoded(reply.files["reference.png"]),
                aligned=[dict(number=j) for j in info["answer"]["rows"]],
            )
    elif "title.png" in reply.files:
        output["title_png"] = workspace.encoded(reply.files["title.png"])
    return output


class ReadTools:
    """Two stateless operations sharing the original lock, tab lifetime and owner."""

    def __init__(self, room, quotes):
        self.room = room
        self.quotes = quotes
        self.normal = room.dispatch

    def dispatch(self, key, msg, send):
        if msg["op"] not in ("detail", "named"):
            return self.normal(key, msg, send)
        named = msg["op"] == "named"
        if named and self.quotes is None:
            raise ValueError("This edition has no caption reader.")
        room = self.room
        with room.lock:
            if key not in room.tabs:
                raise ValueError("This tab has expired.")
            stamp, tab = room.tabs[key]
            tick = monotonic()
            if tick - stamp > 1200:
                room.tabs.pop(key)[1].close()
                raise ValueError("This tab has expired.")
            room.tabs.move_to_end(key)
            try:
                q = request(tab, msg)
                if named:
                    answer = self.quotes.ask(q, model=room.core)
                else:
                    answer = room.core.ask(
                        q,
                        page=tab.slot["page"],
                        arm="ink",
                        budget=2560,
                        limit=msg["limit"],
                    )
                shown = report(answer, named, tick)
                tab.reset()
                tab.slot["question"] = q
                return tab.state() | dict(answer=shown)
            finally:
                room.tabs[key] = (monotonic(), tab)


@contextmanager
def opened(args=None, *, named=True):
    """Compose a single HTTP owner before it accepts the first request."""
    quotes = None
    if named:
        from .named_forms import Quotes

        quotes = Quotes()
    with serve.opened(args) as room:
        tools = ReadTools(room, quotes)
        room.script = controls(room.script, named=named)
        room.style += b"\n" + (ASSETS / "reading_tools.css").read_bytes()
        room.dispatch = tools.dispatch
        try:
            yield room
        finally:
            room.dispatch = tools.normal


def main():
    with opened() as room:
        print(f"http://127.0.0.1:{room.server_port}/", flush=True)
        try:
            room.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
