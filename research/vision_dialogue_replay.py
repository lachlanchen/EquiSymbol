"""Exercise a pictured first turn and a factual correction through the ordinary web endpoint."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import time

import requests
from research.vision_printed_language import render
from research.vision_data import atom

OUT = Path("evidence/multimodal/http")
NOTES = [
    ("请把四张绿色船票送到东码头。", ("four", "4"), "green", "east"),
    ("请把两张白色船票送到南码头。", ("two", "2"), "white", "south"),
]


def marked(text, counts, colour, location):
    words = set(re.findall(r"[a-z]+|[0-9]+", text.lower()))
    return dict(count=bool(set(counts) & words), colour=colour in words,
                direction=bool({location, location+"ern"} & words),
                place=bool({"pier","dock","wharf","jetty","port","terminal"} & words),
                ticket=bool({"ticket","tickets"} & words))


def dialogue(device, keep_checkpoint=False):
    weights = hashlib.sha256(Path("models/vision-chat/adapter.safetensors").read_bytes()).hexdigest()
    stem = f"dialogue-{weights[:12]}" if keep_checkpoint else "dialogue"
    path = OUT / f"{stem}-{device}.json"
    if path.exists():
        existing=json.loads(path.read_text())
        if existing["weights"] != weights:
            raise RuntimeError("A different checkpoint now serves this chat")
        return
    cases = []
    for sentence, count, colour, location in NOTES:
        buf = io.BytesIO()
        render(sentence).save(buf, format="PNG")
        image = buf.getvalue()
        image_sha = hashlib.sha256(image).hexdigest()
        source = OUT / ("note-"+image_sha[:12]+".png")
        source.write_bytes(image)
        turns = [dict(role="user",text="Please translate the pictured note into English.",image=base64.b64encode(image).decode())]
        responses = []
        for step in range(2):
            if step:
                turns.append(dict(role="user",text="更正一下，数量改成七张，其他细节照旧。请用一句英文写出改好的指令。"))
            begin = time.perf_counter()
            r = requests.post("http://127.0.0.1:8182/v1/chat",json=dict(messages=turns,max_tokens=72),timeout=240)
            r.raise_for_status()
            row = r.json()
            row["seconds"] = time.perf_counter()-begin
            if (row["device"],row["adapter_sha256"]) != (device, weights):
                raise RuntimeError(f"Received {row['device']} or changed checkpoint; need {device}")
            png = base64.b64decode(row.pop("predicted_ink_png"), validate=True)
            png_sha = hashlib.sha256(png).hexdigest()
            (OUT / ("reply-"+png_sha[:16]+".png")).write_bytes(png)
            row["ink_sha256"] = png_sha
            row["fields"] = marked(row["text"],("seven","7") if step else count,colour,location)
            if step:
                row["fields"]["old_count_absent"] = not marked(row["text"],count,colour,location)["count"]
            row["complete"] = all(row["fields"].values()) and row["stop"] == "eos"
            responses.append(row)
            turns.append(dict(role="assistant",text=row["text"]))
            print(row["device"],row["text"],row["complete"],flush=True)
        cases.append(dict(sentence=sentence,image=image_sha,requests=[t["text"] for t in turns if t["role"]=="user"],outputs=responses))
    atom(path,dict(weights=weights,protocol=hashlib.sha256(Path("research/vision-dialogue-replay.md").read_bytes()).hexdigest(),cases=cases))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("device",choices=["cpu","cuda"])
    parser.add_argument("--keep-checkpoint", action="store_true",
                        help="Keep this deployment's results alongside earlier checkpoints.")
    args = parser.parse_args()
    dialogue(args.device, args.keep_checkpoint)
