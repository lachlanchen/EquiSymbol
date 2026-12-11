"""Address the four recorded CrossWOZ example replies to the original annotated turns."""
import json
from zipfile import ZipFile

from research.native_glyph_data import PUBLIC, RUN, put, read, sha
from research.vision_paths import raw_root


def main():
    work = RUN / "dialogue"
    dataset = raw_root() / "crosswoz/val.json.zip"
    if sha(dataset) != read(PUBLIC/"dialogue-data.json")["sources"]["crosswoz"]["val"]:
        raise ValueError("CrossWOZ validation differs from the enrolled collection")
    with ZipFile(dataset) as z:
        raw = json.loads(z.read("val.json"))
    records = []
    snapshots = {name: [r for r in read(work/(name+".json"))["samples"] if r["domain"]=="crosswoz"]
                 for name in ("parent","candidate")}
    for before, after in zip(*snapshots.values(), strict=True):
        if before["group"]!=after["group"] or before["prompt"]!=after["prompt"]:
            raise ValueError("Saved generations used different conversations")
        key = after["group"].removeprefix("cross/")
        dialogue = raw[key]["messages"]
        suffix = "<|im_end|><|im_start|>assistant\n"
        matching = [i+1 for i,r in enumerate(dialogue[:-1]) if r["role"]=="usr" and
                    after["prompt"].endswith("user\n"+r["content"]+suffix)]
        if len(matching)!=1 or dialogue[matching[0]]["role"]!="sys":
            raise ValueError("Example cannot be located unambiguously")
        turn = matching[0]
        gold = dialogue[turn]["content"]
        answers = {k:dict(text=r["output"],stop=r["stop"],exact=r["output"]==gold and r["stop"]=="eos")
                   for k,r in (("base",before),("dialogue",after))}
        records.append(dict(group=key,turn=turn,question=dialogue[turn-1]["content"],
                        reference=gold,acts=dialogue[turn]["dialog_act"],answers=answers))
    if len(records)!=4:
        raise ValueError("The original sample should contain four CrossWOZ generations")
    training = read(work/"decision.json")
    put(PUBLIC/"terminal/crosswoz-examples.json",dict(original_zip_sha256=sha(dataset),
        selection="First four saved CrossWOZ examples in the group-hashed validation order, inspected after fitting",
        base=training["parent"],dialogue=training["weights"],records=records))


if __name__ == "__main__":
    main()
