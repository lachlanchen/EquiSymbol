"""Publish the parse of the exact Shuowen entry already displayed for each head."""

import gzip
import json
import unicodedata
from pathlib import Path

from research.chat_assets import checksum
from research.vision_paths import ilm_root


def export():
    desk = Path("docs/glyphs")
    release = json.loads((desk / "release.json").read_bytes())
    source = ilm_root() / "datasets/ilm_etym/zh/shuowen.jsonl.gz"
    if checksum(source) != release["editions"]["shuowen"]:
        raise ValueError(
            "The component analysis and the visible excerpts require the same edition."
        )
    first = {
        head: entry["shuowen"][0]
        for p in (desk / "sources").glob("*.json")
        for head, entry in json.loads(p.read_bytes()).items()
        if entry.get("shuowen")
    }
    graph = {}
    with gzip.open(source, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            head = row["char"]
            if head not in first or first[head][0] != row["id"]:
                continue
            text = row["text"]
            if first[head][2] != text:
                raise ValueError("Displayed quotation differs from the analyzed entry")
            edges = []
            for char in dict.fromkeys(row.get("components", [])):
                if (
                    len(char) != 1
                    or char == head
                    or not unicodedata.name(char, "").startswith(
                        ("CJK UNIFIED IDEOGRAPH-", "CJK COMPATIBILITY IDEOGRAPH-")
                    )
                ):
                    continue
                role = "构件"
                if row.get("formation") == "phono-semantic compound":
                    if char in row.get("phonetic", []) and char + "聲" in text:
                        role = "声符"
                    elif char in row.get("semantic", []) and (
                        "从" + char in text or "從" + char in text
                    ):
                        role = "意符"
                edges.append([char, role])
            if edges:
                graph[head] = [row["id"], edges]
    payload = dict(
        edition=release["editions"]["shuowen"],
        heads=len(graph),
        edges=sum(len(v[1]) for v in graph.values()),
        items=graph,
    )
    (desk / "components.json").write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )
    print(payload["heads"], payload["edges"], graph["清"])


if __name__ == "__main__":
    export()
