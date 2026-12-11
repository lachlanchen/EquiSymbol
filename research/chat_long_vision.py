"""Ask the training checkpoint a free question with optional image and native output ink."""
import argparse
import base64
import json
from pathlib import Path

from PIL import Image


def main():
    from radial.long_vision import LongVisionChat
    from research.long_vision_data import RUN, checksum
    parser=argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--ink", type=Path)
    args=parser.parse_args()
    weights=args.checkpoint
    if weights is None:
        best=json.loads((RUN/"best.json").read_bytes())
        weights=RUN/best["directory"]/"model.safetensors"
        if checksum(weights)!=json.loads((weights.parent/"state.json").read_bytes())["weights"]:
            raise RuntimeError("Selected checkpoint failed its digest check")
    chat=LongVisionChat(args.device, Path("models/vision-chat/controls/natural-formation.safetensors"), weights)
    pictures=[]
    content=[]
    if args.image:
        with Image.open(args.image) as im:
            pictures.append(im.convert("RGB"))
        content.append({"type":"image"})
    content.append({"type":"text","text":args.prompt})
    result=chat.generate([{"role":"user","content":content}],pictures,args.limit,pixels=args.ink is not None)
    if args.ink is not None:
        args.ink.write_bytes(base64.b64decode(result.pop("predicted_ink_png"),validate=True))
    print(json.dumps(dict(checkpoint=checksum(weights),**result),ensure_ascii=False))


if __name__=="__main__":
    main()
