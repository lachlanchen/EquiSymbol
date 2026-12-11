"""Inference from one authenticated EquiSymbol checkpoint, including the learned ink output."""
import argparse
import base64
import hashlib
import io
import json
import struct
from pathlib import Path

from PIL import Image
import torch
from safetensors.torch import load

from radial.native_glyph import ASSETS, NativeGlyphLM, codec
from radial.native_decode import generate_cached

RUN = Path(".local/native-glyph-v1")


def restore(folder=None):
    live = RUN/"checkpoint.json"
    decision = RUN/"dialogue/preferred.json"
    reading = RUN/"source-copy/selection.json"
    bilingual = RUN/"parallel/selection.json"
    balanced = RUN/"balanced/selection.json"
    deployed = ASSETS/"release.json"
    if folder is None and deployed.is_file():
        release = json.loads(deployed.read_bytes())
        if release.get("stage") == "grounded":
            selection = Path(__file__).resolve().parents[1]/"evidence/native-grounded-v1/decision.json"
            decision_bytes = selection.read_bytes()
            decision_record = json.loads(decision_bytes)
            if (hashlib.sha256(decision_bytes).hexdigest() != release["selection"]
                    or not decision_record["qualified"] or decision_record["weights"] != release["weights"]):
                raise ValueError("Grounded model differs from the release decision")
            folder = ASSETS
    if folder is None and balanced.is_file():
        blend = json.loads(balanced.read_bytes())
        if blend["qualified"]:
            older = json.loads(bilingual.read_bytes())
            folder = RUN/"balanced/terminal"
            signed = json.loads((folder/"release.json").read_bytes())
            if (signed["weights"]!=blend["weights"] or signed["parent"]!=older["parent"]
                or signed["bilingual"]!=older["weights"] or signed["coefficient"]!=.5):
                raise ValueError("Midpoint checkpoint binding failed")
    if folder is None and bilingual.is_file():
        final = json.loads(bilingual.read_bytes())
        if final["qualified"]:
            previous = json.loads(reading.read_bytes())
            predecessor = previous["weights"] if previous["qualified"] else previous["parent"]
            folder = RUN/"parallel/terminal"
            signed = json.loads((folder/"release.json").read_bytes())
            if final["parent"] != predecessor or signed["parent"] != predecessor or signed["weights"] != final["weights"]:
                raise ValueError("Bilingual checkpoint binding failed")
    if folder is None and reading.exists() and decision.exists():
        candidate = json.loads(reading.read_bytes())
        choice = json.loads(decision.read_bytes())
        predecessor = choice["candidate"] if choice["preferred"]=="candidate" else choice["parent"]
        if candidate["qualified"] and candidate["parent"]==predecessor:
            folder = RUN/"source-copy/terminal"
            signed = json.loads((folder/"release.json").read_bytes())
            if signed["weights"]!=candidate["weights"] or signed["parent"]!=predecessor:
                raise ValueError("Source reading checkpoint binding failed")
    if folder is None and decision.is_file():
        choice = json.loads(decision.read_bytes())
        if choice["preferred"] == "candidate":
            folder = RUN/"dialogue/terminal"
            signed = json.loads((folder/"release.json").read_bytes())
            if signed["weights"]!=choice["candidate"] or signed["parent"]!=choice["parent"]:
                raise ValueError("Conversation checkpoint binding failed")
    use_live = folder is None and live.is_file()
    directory = Path(folder) if folder is not None else ASSETS
    source = live if use_live else directory/"release.json"
    weights = RUN/"preview.safetensors" if use_live else directory/"model.safetensors"
    for _ in range(2):
        receipt = json.loads(source.read_bytes())
        blob = weights.read_bytes()
        if hashlib.sha256(blob).hexdigest() == receipt["weights"]:
            break
    else:
        raise ValueError("Checkpoint integrity check failed")
    size = struct.unpack("<Q",blob[:8])[0]
    header = json.loads(blob[8:8+size])["__metadata__"]
    if (header.get("model")!="EquiSymbol Native Glyph LM" or header.get("initialization")!="random"
        or int(header["step"])!=receipt["step"]):
        raise ValueError("Checkpoint metadata differs from its release")
    if receipt.get("source_copy_rank"):
        from radial.native_copy import NativeCopyLM
        model = NativeCopyLM(rank=receipt["source_copy_rank"])
    else:
        model = NativeGlyphLM()
    model.load_state_dict(load(blob),strict=True)
    return model.eval(),codec(),receipt


def generate(messages,picture,limit,folder=None):
    torch.set_num_threads(2)
    model,tok,receipt = restore(folder)
    out,strip = generate_cached(model,tok,messages,picture,limit)
    encoded=io.BytesIO()
    strip.save(encoded,format="PNG")
    return dict(**out,base="EquiSymbol Native Glyph LM",step=receipt["step"],
        parameters=sum(p.numel() for p in model.parameters()),weights=receipt["weights"],
        predicted_ink_png=base64.b64encode(encoded.getvalue()).decode())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--image",type=Path)
    p.add_argument("--ink",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--limit",type=int,default=64)
    a=p.parse_args()
    picture=None
    if a.image:
        with Image.open(a.image) as im:
            picture=im.convert("L")
    result=generate([("user",a.question)],picture,a.limit,a.checkpoint)
    ink=base64.b64decode(result.pop("predicted_ink_png"))
    if a.ink:
        a.ink.write_bytes(ink)
    print(json.dumps(result,ensure_ascii=False))
