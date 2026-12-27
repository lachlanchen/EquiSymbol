"""A quotation tool on the shared reading desk. No separate vision model process."""

from contextlib import contextmanager
from time import monotonic
from . import workbench, quoted_fields
from .visual_dialogue import workspace


def report(reply, started):
    info = reply.report
    show = dict(
        size=len(reply.glyphs) if reply.eqg else 0,
        first=None,
        seconds=monotonic() - started,
        complete=info["complete"],
        stop=reply.stop,
        status=info["status"],
        trace=info,
        mode="fields",
        arm=info["mode"],
        route="quotation",
        text=None,
    )
    if reply.eqg is not None:
        show.update(
            stream=workspace.encoded(reply.eqg),
            png=workspace.encoded(reply.png),
            hash=reply.glyphs.fingerprint,
            sheet=workspace.encoded(reply.files["reference.png"]),
            aligned=[dict(number=j) for j in info["answer"]["rows"]],
        )
    elif "title.png" in reply.files:
        show["title_png"] = workspace.encoded(reply.files["title.png"])
    return show


def controls(script):
    text = script.decode()
    # The desk builds its actual script at assembly. Never guess at a stale client.
    replacements = [
        (
            "function readingControls() {",
            """const fieldsButton = node("button", "reading-action");
fieldsButton.id = "quote_fields";
fieldsButton.type = "button";
fieldsButton.hidden = true;
toolsButton.before(fieldsButton);
fieldsButton.onclick = () => run(() => submit("fields"));

function readingControls() {
  fieldsButton.hidden = !!ui.source || ui.mode !== "illustrate";
  fieldsButton.textContent = lang("Quote entry", "图文摘录");
  fieldsButton.title = lang("Quote drawings and lines from an entry in the local dictionary.", "从本机词典的一条记录中依次摘出原图和原文。");""",
        ),
        (
            'if (data.mode === "named" && data.stream) showOrigin(out, data);',
            'if (["named", "fields"].includes(data.mode) && data.stream) showOrigin(out, data);',
        ),
        (
            "function matchProblem(data) {",
            """function matchProblem(data) {
  if (data.mode === "fields") {
    const s = {empty: lang("The model stopped without quoting a line.", "模型停止时没有摘录任何一行。"),
      incomplete_title: lang("The title was incomplete.", "条目名称没有读完。"),
      title_absent: lang("No matching title in this local edition.", "本机词典中未匹配到条目。"),
      unprintable: lang("The entry could not be displayed.", "该条目无法排印。")};
    return s[data.status] || data.status;
  }""",
        ),
    ]
    for before, after in replacements:
        if text.count(before) != 1:
            raise RuntimeError("Different desk interface")
        text = text.replace(before, after)
    return text.encode()


class Fields:
    def __init__(self, room, mode):
        self.room = room
        self.reader = quoted_fields.Quotations(room.core, mode=mode)
        self.previous = room.dispatch

    def dispatch(self, key, msg, send):
        if msg["op"] != "fields":
            response = self.previous(key, msg, send)
            if msg["op"] == "hello" and "model" in response:
                model = dict(response["model"])
                parts = dict(model.get("components", {}))
                add = {
                    "field_writer": sum(
                        p.numel() for p in self.reader.writer.model.parameters()
                    ),
                    "field_locator": sum(
                        p.numel() for p in self.reader.eye.network.parameters()
                    ),
                }
                model.update(
                    parameters=model["parameters"] + sum(add.values()),
                    components=parts | add,
                    fields=self.reader.weights,
                )
                return dict(response, model=model)
            return response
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
                q = workbench.request(tab, dict(msg, op="named"))
                shown = report(self.reader.ask(q), tick)
                tab.reset()
                tab.slot["question"] = q
                return tab.state() | dict(answer=shown)
            finally:
                room.tabs[key] = (monotonic(), tab)


@contextmanager
def opened(args=None, *, mode="ink"):
    with workbench.opened(args) as room:
        tools = Fields(room, mode)
        room.script = controls(room.script)
        room.dispatch = tools.dispatch
        try:
            yield room
        finally:
            room.dispatch = tools.previous


def main():
    import argparse

    cli = argparse.ArgumentParser(description=__doc__, add_help=False)
    cli.add_argument("--coordinates", choices=("fixed", "ink"), default="ink")
    options, args = cli.parse_known_args()
    if "--shelf" not in args:
        args.append("--shelf")
    with opened(args, mode=options.coordinates) as room:
        print(f"http://127.0.0.1:{room.server_port}/", flush=True)
        try:
            room.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
