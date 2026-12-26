"""Build the complete, fixed reading-desk gallery from verified replies."""

from hashlib import sha256
from html import escape
from pathlib import Path
import json

A = Path("evidence/stream-v1/reading-gain")
PIN = "8682f813fda60454000c64b640775cb7c9312b689c7fb35f6e3d1b18df063d90"


def main():
    data = (A / "demo.json").read_bytes()
    assert sha256(data).hexdigest() == PIN
    info = json.loads(data)
    readers = info["arms"]
    pages = [
        "# What did the two readers write?",
        "[Experiment](README.md) · [Questions fixed in advance](desk.md) · [Recorded run](desk.json) · [Scores and file hashes](demo.json)",
        "The same 8B reader ran twice, first with its original weights and then with twenty replacement vectors (Gain). The two runs each answered **14/16 pictured and 15/16 typed** chart questions correctly. Both failed to reproduce their own earlier answer exactly in either format. The chart keys apply only to these four illustrations. The eight everyday prompts have no assigned scores.",
        "Each line links the original image of the reply, the glyph stream you can feed back and the raw decisions. Text in the tables is a transcription with line breaks preserved. A cap means the reader reached the length limit. Chart questions allowed 32 decisions, other questions 96.",
        "## Charts",
    ]
    verified = set()

    def write(label, entries):
        pages.extend(
            [
                label,
                "| Reader | Input | Transcription | End | Files |\n|---|---|---|---|---|",
            ]
        )
        for reader, mode, suffix, record in entries:
            files = []
            text = escape(record["text"]).replace("|", "&#124;").replace("\n", "<br>")
            for file, key, title in (
                ("answer.png", "png", "PNG"),
                ("answer.eqg", "answer", "glyphs"),
                ("decisions.eqg", None, "decisions"),
            ):
                rel = f"{reader}/{suffix}/{mode}/{file}"
                digest = sha256((A / "examples" / rel).read_bytes()).hexdigest()
                assert info["examples"][rel] == digest and (
                    key is None or digest == record[key]
                ), rel
                assert rel not in verified
                verified.add(rel)
                files.append(f"[{title}](examples/{rel})")
            pages[-1] += (
                f"\n| {reader.title()} | {mode} | {text} | {record['stop']} | {' · '.join(files)} |"
            )

    for category, size in (("chart", 16), ("ordinary", 8)):
        if category == "ordinary":
            pages.append("## Bilingual questions without a page")
        for j in range(size):
            entries = []
            prompts = set()
            for reader in ("original", "gain"):
                for mode in ("pictured", "typed"):
                    x = readers[reader]
                    if category == "chart":
                        item = x["charts"][mode]["cases"][j]
                        assert item["id"] == j + 1
                        prompts.add(
                            (item["question"], item["source"], item["expected"])
                        )
                    else:
                        item = x["ordinary"][mode][j]
                        prompts.add((item["question"], None, None))
                    entries.append(
                        (reader, mode, f"{category}/{j+1:02}", item["reply"])
                    )
            ((prompt, source, expected),) = prompts
            extra = ""
            if source:
                assert (
                    A.parent / "survey-reader" / "sources" / (source + ".png")
                ).exists()
                extra = f"\n\n[Source image](../survey-reader/sources/{source}.png) · Expected **{expected}**"
            write(f"### {j+1}. {prompt}{extra}", entries)
    pages.append("## Reusing an answer as input")
    for reader in ("original", "gain"):
        pair = readers[reader]["copying"]
        assert not any(pair[mode]["literal"] for mode in ("eqg", "png"))
        source = f"examples/{reader}/{pair['source']}/answer.png"
        assert (A / source).exists()
        write(
            f"### {reader.title()} · [Earlier answer]({source})",
            [(reader, mode, "copy", pair[mode]["reply"]) for mode in ("eqg", "png")],
        )
    assert len(verified) == 300 and verified == set(info["examples"])
    (A / "gallery.md").write_text("\n\n".join(pages) + "\n")


if __name__ == "__main__":
    main()
